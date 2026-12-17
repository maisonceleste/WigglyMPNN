import argparse
import os.path

def main(args):
    import json, time, os, sys, glob
    import shutil
    import warnings
    import numpy as np
    import torch
    from torch import optim
    from torch.utils.data import DataLoader
    import queue
    import copy
    import torch.nn as nn
    import torch.nn.functional as F
    import random
    import os.path
    import subprocess
    from concurrent.futures import ProcessPoolExecutor    
    from concurrent.futures import Future
    from bfactor_data_utils import worker_init_fn, get_pdbs, loader_pdb, build_training_clusters, PDB_dataset, StructureDataset, StructureLoader
    from bfactor_model_utils import featurize, masked_mse_loss, correlation_metrics, get_std_opt, BFactorMPNN

    scaler = torch.cuda.amp.GradScaler()
     
    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

    base_folder = time.strftime(args.path_for_outputs, time.localtime())

    if base_folder[-1] != '/':
        base_folder += '/'
    if not os.path.exists(base_folder):
        os.makedirs(base_folder)
    subfolders = ['model_weights']
    for subfolder in subfolders:
        if not os.path.exists(base_folder + subfolder):
            os.makedirs(base_folder + subfolder)

    PATH = args.previous_checkpoint

    logfile = base_folder + 'log.txt'
    if not PATH:
        with open(logfile, 'w') as f:
            f.write('Epoch\tTrain_MSE\tTrain_MAE\tTrain_RMSE\tValidation_MSE\tValidation_MAE\tValidation_RMSE\n')

    data_path = args.path_for_training_data
    params = {
        "LIST"    : f"{data_path}/list.csv", 
        "VAL"     : f"{data_path}/valid_clusters.txt",
        "TEST"    : f"{data_path}/test_clusters.txt",
        "DIR"     : f"{data_path}",
        "DATCUT"  : "2030-01-01",
        "RESCUT"  : args.rescut, #resolution cutoff for PDBs
        "HOMO"    : 0.70 #min seq.id. to detect homo chains
    }


    LOAD_PARAM = {'batch_size': 1,
                  'shuffle': True,
                  'pin_memory':False,
                  'num_workers': 0}

   
    if args.debug:
        args.num_examples_per_epoch = 50
        args.max_protein_length = 1000
        args.batch_size = 1000

    train, valid, test = build_training_clusters(params, args.debug)
     
    train_set = PDB_dataset(list(train.keys()), loader_pdb, train, params)
    train_loader = torch.utils.data.DataLoader(train_set, worker_init_fn=worker_init_fn, **LOAD_PARAM)
    valid_set = PDB_dataset(list(valid.keys()), loader_pdb, valid, params)
    valid_loader = torch.utils.data.DataLoader(valid_set, worker_init_fn=worker_init_fn, **LOAD_PARAM)
    test_set = PDB_dataset(list(test.keys()), loader_pdb, test, params)
    test_loader = torch.utils.data.DataLoader(test_set, worker_init_fn=worker_init_fn, **LOAD_PARAM)


    model = BFactorMPNN(node_features=args.hidden_dim, 
                        edge_features=args.hidden_dim, 
                        hidden_dim=args.hidden_dim, 
                        num_encoder_layers=args.num_encoder_layers, 
                        k_neighbors=args.num_neighbors, 
                        dropout=args.dropout, 
                        augment_eps=args.backbone_noise)
    model.to(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


    if PATH:
        checkpoint = torch.load(PATH)
        total_step = checkpoint['step'] #write total_step from the checkpoint
        epoch = checkpoint['epoch'] #write epoch from the checkpoint
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        total_step = 0
        epoch = 0

    optimizer = get_std_opt(model.parameters(), args.hidden_dim, total_step)


    if PATH:
        optimizer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


    class InlineExecutor:
        """Run debug data preparation in-process (avoids macOS shared memory)."""
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def submit(self, fn, *fn_args, **fn_kwargs):
            future = Future()
            try:
                future.set_result(fn(*fn_args, **fn_kwargs))
            except Exception as error:
                future.set_exception(error)
            return future

    # Synchronous preparation works reliably with PyTorch's macOS CPU builds.
    with InlineExecutor() as executor:
        q = queue.Queue(maxsize=3)
        p = queue.Queue(maxsize=3)
        r = queue.Queue(maxsize=3)
        for i in range(3):
            q.put_nowait(executor.submit(get_pdbs, train_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
            p.put_nowait(executor.submit(get_pdbs, valid_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
            r.put_nowait(executor.submit(get_pdbs, test_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
        pdb_dict_train = q.get().result()
        pdb_dict_valid = p.get().result()
       
        dataset_train = StructureDataset(pdb_dict_train, truncate=None, max_length=args.max_protein_length) 
        dataset_valid = StructureDataset(pdb_dict_valid, truncate=None, max_length=args.max_protein_length)
        pdb_dict_test = r.get().result()
        dataset_test = StructureDataset(pdb_dict_test, truncate=None, max_length=args.max_protein_length)
        
        loader_train = StructureLoader(dataset_train, batch_size=args.batch_size)
        loader_valid = StructureLoader(dataset_valid, batch_size=args.batch_size)
        loader_test = StructureLoader(dataset_test, batch_size=args.batch_size)
        
        reload_c = 0 
        best_validation_mse = float('inf')
        best_checkpoint = None
        for e in range(args.num_epochs):
            t0 = time.time()
            e = epoch + e
            model.train()
            train_squared_error, train_absolute_error, train_weights = 0., 0., 0.
            if e % args.reload_data_every_n_epochs == 0:
                if reload_c != 0:
                    pdb_dict_train = q.get().result()
                    dataset_train = StructureDataset(pdb_dict_train, truncate=None, max_length=args.max_protein_length)
                    loader_train = StructureLoader(dataset_train, batch_size=args.batch_size)
                    pdb_dict_valid = p.get().result()
                    dataset_valid = StructureDataset(pdb_dict_valid, truncate=None, max_length=args.max_protein_length)
                    loader_valid = StructureLoader(dataset_valid, batch_size=args.batch_size)
                    pdb_dict_test = r.get().result()
                    dataset_test = StructureDataset(pdb_dict_test, truncate=None, max_length=args.max_protein_length)
                    loader_test = StructureLoader(dataset_test, batch_size=args.batch_size)
                    q.put_nowait(executor.submit(get_pdbs, train_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
                    p.put_nowait(executor.submit(get_pdbs, valid_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
                    r.put_nowait(executor.submit(get_pdbs, test_loader, 1, args.max_protein_length, args.num_examples_per_epoch))
                reload_c += 1
            for _, batch in enumerate(loader_train):
                start_batch = time.time()
                X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all, bfac_target = featurize(batch, device)
                elapsed_featurize = time.time() - start_batch
                optimizer.zero_grad()
                mask_for_loss = mask
                prediction = None
                
                if args.mixed_precision:
                    with torch.cuda.amp.autocast():
                        prediction = model(X, mask, residue_idx, chain_encoding_all)
                        loss = masked_mse_loss(prediction, bfac_target, mask_for_loss)
           
                    scaler.scale(loss).backward()
                     
                    if args.gradient_norm > 0.0:
                        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_norm)

                    scaler.step(optimizer)
                    scaler.update()
                else:
                    prediction = model(X, mask, residue_idx, chain_encoding_all)
                    loss = masked_mse_loss(prediction, bfac_target, mask_for_loss)
                    loss.backward()

                    if args.gradient_norm > 0.0:
                        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_norm)

                    optimizer.step()
                
                error = prediction.detach() - bfac_target
                train_squared_error += torch.sum(error.square() * mask_for_loss).item()
                train_absolute_error += torch.sum(error.abs() * mask_for_loss).item()
                train_weights += torch.sum(mask_for_loss).item()

                total_step += 1

            model.eval()
            with torch.no_grad():
                validation_squared_error, validation_absolute_error, validation_weights = 0., 0., 0.
                for _, batch in enumerate(loader_valid):
                    X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all, bfac_target = featurize(batch, device)
                    prediction = model(X, mask, residue_idx, chain_encoding_all)
                    mask_for_loss = mask
                    error = prediction - bfac_target
                    validation_squared_error += torch.sum(error.square() * mask_for_loss).item()
                    validation_absolute_error += torch.sum(error.abs() * mask_for_loss).item()
                    validation_weights += torch.sum(mask_for_loss).item()
            
            if train_weights == 0 or validation_weights == 0:
                raise RuntimeError("Training or validation epoch contained no valid residues")
            train_mse = train_squared_error / train_weights
            train_mae = train_absolute_error / train_weights
            train_rmse = np.sqrt(train_mse)
            validation_mse = validation_squared_error / validation_weights
            validation_mae = validation_absolute_error / validation_weights
            validation_rmse = np.sqrt(validation_mse)

            if validation_mse < best_validation_mse:
                best_validation_mse = validation_mse
                best_checkpoint = {
                    'epoch': e + 1,
                    'step': total_step,
                    'num_edges': args.num_neighbors,
                    'noise_level': args.backbone_noise,
                    'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'optimizer_state_dict': optimizer.optimizer.state_dict(),
                    'validation_mse': validation_mse,
                }
                torch.save(best_checkpoint, base_folder + 'model_weights/best_validation.pt')

            train_mse_ = f"{train_mse:.4f}"
            train_mae_ = f"{train_mae:.4f}"
            train_rmse_ = f"{train_rmse:.4f}"
            validation_mse_ = f"{validation_mse:.4f}"
            validation_mae_ = f"{validation_mae:.4f}"
            validation_rmse_ = f"{validation_rmse:.4f}"
    
            t1 = time.time()
            dt = np.format_float_positional(np.float32(t1-t0), unique=False, precision=1) 
            with open(logfile, 'a') as f:
                f.write(f'epoch: {e+1}, step: {total_step}, time: {dt}, train_mse: {train_mse_}, train_mae: {train_mae_}, train_rmse: {train_rmse_}, valid_mse: {validation_mse_}, valid_mae: {validation_mae_}, valid_rmse: {validation_rmse_}\n')
            print(f'epoch: {e+1}, step: {total_step}, time: {dt}, train_mse: {train_mse_}, train_mae: {train_mae_}, train_rmse: {train_rmse_}, valid_mse: {validation_mse_}, valid_mae: {validation_mae_}, valid_rmse: {validation_rmse_}')
            
            checkpoint_filename_last = base_folder+'model_weights/epoch_last.pt'.format(e+1, total_step)
            torch.save({
                        'epoch': e+1,
                        'step': total_step,
                        'num_edges' : args.num_neighbors,
                        'noise_level': args.backbone_noise,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.optimizer.state_dict(),
                        }, checkpoint_filename_last)

            if (e+1) % args.save_model_every_n_epochs == 0:
                checkpoint_filename = base_folder+'model_weights/epoch{}_step{}.pt'.format(e+1, total_step)
                torch.save({
                        'epoch': e+1,
                        'step': total_step,
                        'num_edges' : args.num_neighbors,
                        'noise_level': args.backbone_noise, 
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.optimizer.state_dict(),
                        }, checkpoint_filename)

        if best_checkpoint is None or len(dataset_test) == 0 or len(loader_test) == 0:
            raise RuntimeError("No validation checkpoint or no usable test examples were produced")
        model.load_state_dict(best_checkpoint['model_state_dict'])
        model.eval()
        test_squared_error, test_absolute_error, test_weights = 0., 0., 0.
        test_predictions, test_targets = [], []
        with torch.no_grad():
            for batch in loader_test:
                X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all, bfac_target = featurize(batch, device)
                prediction = model(X, mask, residue_idx, chain_encoding_all)
                error = prediction - bfac_target
                test_squared_error += torch.sum(error.square() * mask).item()
                test_absolute_error += torch.sum(error.abs() * mask).item()
                test_weights += torch.sum(mask).item()
                valid_residues = mask.bool()
                test_predictions.append(prediction[valid_residues].cpu())
                test_targets.append(bfac_target[valid_residues].cpu())
        if test_weights == 0:
            raise RuntimeError("Test split contained no valid residues")
        test_mse = test_squared_error / test_weights
        test_mae = test_absolute_error / test_weights
        test_rmse = np.sqrt(test_mse)
        test_predictions = torch.cat(test_predictions)
        test_targets = torch.cat(test_targets)
        test_pearson, test_spearman = correlation_metrics(test_predictions, test_targets)
        pearson_text = f"{test_pearson:.6f}" if np.isfinite(test_pearson) else "undefined"
        spearman_text = f"{test_spearman:.6f}" if np.isfinite(test_spearman) else "undefined"
        with open(base_folder + 'test_metrics.txt', 'w') as f:
            f.write(f"best_epoch: {best_checkpoint['epoch']}\n")
            f.write(f"test_mse: {test_mse:.6f}\n")
            f.write(f"test_mae: {test_mae:.6f}\n")
            f.write(f"test_rmse: {test_rmse:.6f}\n")
            f.write(f"test_pearson: {pearson_text}\n")
            f.write(f"test_spearman: {spearman_text}\n")
        print(f"test (best epoch {best_checkpoint['epoch']}): mse={test_mse:.4f}, mae={test_mae:.4f}, rmse={test_rmse:.4f}, pearson={pearson_text}, spearman={spearman_text}")
        if device.type == 'cuda':
            peak_allocated_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            peak_reserved_gib = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            print(f"CUDA peak memory: allocated={peak_allocated_gib:.2f} GiB, reserved={peak_reserved_gib:.2f} GiB")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    argparser.add_argument("--path_for_training_data", type=str, default="my_path/pdb_2021aug02", help="path for loading training data") 
    argparser.add_argument("--path_for_outputs", type=str, default="./exp_020", help="path for logs and model weights")
    argparser.add_argument("--previous_checkpoint", type=str, default="", help="path for previous model weights, e.g. file.pt")
    argparser.add_argument("--num_epochs", type=int, default=200, help="number of epochs to train for")
    argparser.add_argument("--save_model_every_n_epochs", type=int, default=10, help="save model weights every n epochs")
    argparser.add_argument("--reload_data_every_n_epochs", type=int, default=2, help="reload training data every n epochs")
    argparser.add_argument("--num_examples_per_epoch", type=int, default=1000000, help="number of training example to load for one epoch")
    argparser.add_argument("--batch_size", type=int, default=10000, help="number of tokens for one batch")
    argparser.add_argument("--max_protein_length", type=int, default=10000, help="maximum length of the protein complext")
    argparser.add_argument("--hidden_dim", type=int, default=128, help="hidden model dimension")
    argparser.add_argument("--num_encoder_layers", type=int, default=3, help="number of encoder layers") 
    argparser.add_argument("--num_decoder_layers", type=int, default=3, help="number of decoder layers")
    argparser.add_argument("--num_neighbors", type=int, default=48, help="number of neighbors for the sparse graph")   
    argparser.add_argument("--dropout", type=float, default=0.1, help="dropout level; 0.0 means no dropout")
    argparser.add_argument("--backbone_noise", type=float, default=0.2, help="amount of noise added to backbone during training")   
    argparser.add_argument("--rescut", type=float, default=3.5, help="PDB resolution cutoff")
    argparser.add_argument("--debug", type=bool, default=False, help="minimal data loading for debugging")
    argparser.add_argument("--gradient_norm", type=float, default=-1.0, help="clip gradient norm, set to negative to omit clipping")
    argparser.add_argument("--mixed_precision", type=bool, default=True, help="train with mixed precision")
 
    args = argparser.parse_args()    
    main(args)   
