import torch
from torch_geometric.loader import DataLoader
import pickle
import os
import shutil
import time
import yaml
import argparse
from easydict import EasyDict
import sys
sys.path.append('./')

from datasets.nbody import NBody
from models.EGTN import EGTN
from diffusion.GeoTFM import GeoTFM
from utils.misc import set_seed


def main():
    parser = argparse.ArgumentParser(description='GeoTFM N-body Sampling')
    parser.add_argument('--eval_yaml_file', type=str, default='configs/nbody_fm_sampling.yaml')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--solver', type=str, default=None, choices=['euler', 'midpoint', 'rk4'],
                        help='Optional CLI override for ODE solver')
    parser.add_argument('--num_steps', type=int, default=None,
                        help='Optional CLI override for ODE step count')
    args = parser.parse_args()

    eval_yaml_file = args.eval_yaml_file
    device = args.device

    with open(eval_yaml_file, 'r') as f:
        params = yaml.safe_load(f)
    config = EasyDict(params)
    cond = config.eval.cond
    train_output_path = os.path.join(config.eval.output_base_path, config.eval.train_exp_name)
    print(f'Train output path: {train_output_path}')

    set_seed(config.eval.seed)

    # Locate the saved training YAML inside train_output_path
    default_yaml = 'nbody_fm_cond.yaml' if cond else 'nbody_fm_uncond.yaml'
    train_yaml_file = os.path.join(train_output_path, default_yaml)
    if not os.path.exists(train_yaml_file):
        yamls = [f for f in os.listdir(train_output_path) if f.endswith('.yaml')]
        if not yamls:
            raise FileNotFoundError(f'No training YAML found in {train_output_path}')
        train_yaml_file = os.path.join(train_output_path, yamls[0])

    with open(train_yaml_file, 'r') as f:
        train_params = yaml.safe_load(f)
    train_config = EasyDict(train_params)

    # Inherit model & flow_matching configs from training, then apply eval/CLI overrides
    config.denoise_model = train_config.denoise_model
    config.flow_matching = train_config.flow_matching

    if config.eval.get('solver', None) is not None:
        config.flow_matching.solver = config.eval.solver
    if config.eval.get('num_steps', None) is not None:
        config.flow_matching.num_steps = config.eval.num_steps
    if args.solver is not None:
        config.flow_matching.solver = args.solver
    if args.num_steps is not None:
        config.flow_matching.num_steps = args.num_steps

    if cond and config.eval.cond_mask is None:
        config.eval.cond_mask = train_config.train.cond_mask

    if config.eval.eval_exp_name is None:
        config.eval.eval_exp_name = (
            f"{config.eval.train_exp_name}_eval_{config.flow_matching.solver}_{config.flow_matching.num_steps}"
        )
    eval_output_path = os.path.join(config.eval.output_base_path, config.eval.eval_exp_name)
    print(f'Eval output path: {eval_output_path}')
    os.makedirs(eval_output_path, exist_ok=True)
    shutil.copy(eval_yaml_file, eval_output_path)

    # Load dataset
    dataset = NBody(**config.data)
    dataloader = DataLoader(dataset, batch_size=config.eval.batch_size, shuffle=False)

    # Init network & load checkpoint
    velocity_network = EGTN(**config.denoise_model).to(device)
    model_ckpt_path = os.path.join(train_output_path, f'ckpt_{config.eval.model_ckpt}.pt')
    ckpt = torch.load(model_ckpt_path, map_location=f'cuda:{device}')
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    if any(k.startswith('module.') for k in state_dict):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    velocity_network.load_state_dict(state_dict)
    velocity_network.eval()
    print(f'Model loaded from {model_ckpt_path}')

    flow = GeoTFM(velocity_network=velocity_network, device=device, **config.flow_matching)
    print(f'Sampling with solver={flow.solver}, steps={flow.num_steps}, NFEs={flow.num_nfes()}')

    all_data = []
    t_start = time.time()

    with torch.no_grad():
        for step, data in enumerate(dataloader):
            data = data.to(device)
            model_kwargs = {
                'h': data.h,
                'edge_index': data.edge_index,
                'edge_attr': data.edge_attr,
                'batch': data.batch,
            }

            x_start = data.x

            if cond:
                cond_mask = torch.zeros(1, 1, x_start.size(-1)).to(x_start)
                for interval in config.eval.cond_mask:
                    cond_mask[..., interval[0]: interval[1]] = 1
                model_kwargs['cond_mask'] = cond_mask
                shape_to_pred = x_start[..., ~cond_mask.view(-1).bool()].shape
            else:
                x_start_ = x_start[..., :train_config.train.tot_len]
                shape_to_pred = x_start_.shape
                data.x = x_start_

            model_kwargs['x_given'] = x_start

            x_out = flow.sample(shape=shape_to_pred, model_kwargs=model_kwargs, progress=True)

            if cond:
                mask = cond_mask.view(-1).bool()
                x_full = x_start.clone()
                x_full[..., ~mask] = x_out
                x_out = x_full

            data['x_pred'] = x_out.detach()
            all_data.append(data.cpu())

    elapsed = time.time() - t_start
    samples_save_path = os.path.join(eval_output_path, 'samples.pkl')
    with open(samples_save_path, 'wb') as f:
        pickle.dump(all_data, f)
    print(f'Samples saved to {samples_save_path} in {elapsed:.1f}s ({flow.num_nfes()} NFEs/sample)')


if __name__ == '__main__':
    main()
