import json
import argparse
from trainer import train

def main():
    args = vars(setup_parser().parse_args())
    print(args)
    param = load_json(args["config"])

    args.update(param)  # Add parameters from json

    train(args)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)
    return param


def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/test.json',
                        help='Json file of settings.')

    parser.add_argument('--log_dir', type=str, default='log',
                        help='Json file of settings.')

    parser.add_argument('--seed', default=[1993], type=int, nargs="+",
                            help='the layer index of the E-Prompt')


    return parser

if __name__ == '__main__':
    main()
