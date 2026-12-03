import json
import argparse
from trainer import train

def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    cli_seed, cli_save_dir = args.seed, args.save_dir
    args = vars(args) # Converting argparse Namespace to a dict.
    args.update(param) # Add parameters from json
    if cli_seed is not None:                 # CLI thắng json (dùng cho round 2: seed 1994, 1995)
        args["seed"] = [cli_seed]
    if cli_save_dir is not None:
        args["save_dir"] = cli_save_dir      # thư mục lưu snapshot từng task (chỉ model qkd)

    train(args)

def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple pre-trained incremental learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/cub/quan_adapter.json',
                        help='Json file of settings.')
    parser.add_argument('--exp', type=str, default='task1/align-mote/anchor/20',
                        help='exp.')
    parser.add_argument('--seed', type=int, default=None, help='Ghi đè seed trong json (một seed).')
    parser.add_argument('--save_dir', type=str, default=None, help='Lưu snapshot từng task vào thư mục này.')
    return parser

if __name__ == '__main__':
    main()

# 用量子电路改成任务识别器。