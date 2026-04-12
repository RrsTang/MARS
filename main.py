import sys
import os
import warnings
import argparse
warnings.filterwarnings('ignore')

def parse_args():
    parser = argparse.ArgumentParser(description='运行RecBole模型')
    parser.add_argument('--model', type=str, default='xDeepFM', help='要运行的模型名称')
    parser.add_argument('--dataset', type=str, default='ml-1m-auged', help='要使用的数据集')
    parser.add_argument('--config', type=str, default='ml-1m-auged', help='配置文件')
    parser.add_argument('--use_fuse', type=str, default='None', help='是否融合')
    parser.add_argument('--use_Discriminator', type=str, default='None', help='是否使用dis')
    parser.add_argument('--gpu', type=str, default='0', help='gpu编号')
    parser.add_argument('--div', type=float, default=None, help='多样性惩罚系数')
    parser.add_argument('--temp', type=float, default=None, help='温度参数')
    parser.add_argument('--emb_size', type=int, default=None, help='embedding size')
    parser.add_argument('--batch_size', type=int, default=None, help='batch size')
    parser.add_argument('--cold', type=bool, default=False, help='是否是冷启动')
    parser.add_argument(
        "--nproc", type=int, default=1, help="the number of process in this group"
    )
    parser.add_argument(
        "--ip", type=str, default="localhost", help="the ip of master node"
    )
    parser.add_argument(
        "--port", type=str, default="5678", help="the port of master node"
    )
    parser.add_argument(
        "--world_size", type=int, default=-1, help="total number of jobs"
    )
    parser.add_argument(
        "--group_offset",
        type=int,
        default=0,
        help="the global rank offset of this group",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    recbole_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'RecBole'))
    sys.path.append(recbole_path)
    from recbole.quick_start.quick_start import run_recbole

    
    script_directory = os.path.dirname(os.path.abspath(__file__))
    config_name = args.config
    config_file = script_directory + '/' + config_name + '.yaml'

    config_dict = {}
    if args.use_fuse  == 'True':
        config_dict['use_fuse'] = True
    elif args.use_fuse == 'False':
        config_dict['use_fuse'] = False
    if args.use_Discriminator == 'True':
        config_dict['use_Discriminator'] = True
    elif args.use_Discriminator == 'False':
        config_dict['use_Discriminator'] = False
    if args.div is not None:
        config_dict['lambda_div'] = args.div
    if args.temp is not None:
        config_dict['temp'] = args.temp
    if args.emb_size is not None:
        config_dict['embedding_size'] = args.emb_size
    if args.batch_size is not None:
        config_dict['train_batch_size'] = args.batch_size
    if args.cold:
        config_dict['benchmark_filename'] = ['part1', 'part2', 'part3']
        config_dict['warmup'] = False

    run_recbole(model=args.model, dataset=args.dataset, config_file_list=[config_file], config_dict=config_dict)

if __name__ == '__main__':
    main()