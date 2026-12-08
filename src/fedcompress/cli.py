import argparse
from .config import load_config


def main():
    parser = argparse.ArgumentParser(prog="fedcompress")
    commands = parser.add_subparsers(dest="command",required=True)
    p=commands.add_parser("run",help="Run one local or remote experiment")
    p.add_argument("--config",required=True); p.add_argument("--out",default="results"); p.add_argument("--workers",nargs="+")
    p=commands.add_parser("suite",help="Run factorial matrix locally")
    p.add_argument("--matrix",required=True); p.add_argument("--out",default="results"); p.add_argument("--dry-run",action="store_true")
    p=commands.add_parser("analyze",help="Analyse completed runs")
    p.add_argument("--input",default="results"); p.add_argument("--out",default="analysis")
    p=commands.add_parser("worker",help="Start one private HTTP training worker")
    p.add_argument("--config",required=True); p.add_argument("--id",type=int,required=True); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    if args.command=="run":
        from .runner import run
        print(run(load_config(args.config),args.out,args.workers))
    elif args.command=="suite":
        from .suite import suite
        suite(args.matrix,args.out,args.dry_run)
    elif args.command=="analyze":
        from .analysis import analyze
        analyze(args.input,args.out)
    elif args.command=="worker":
        from .runner import setup,partitions
        from .worker import Worker
        from .transport import serve
        cfg=load_config(args.config)
        if not 0<=args.id<cfg.clients: parser.error("client id out of range")
        train, idx, labels, _, _ = setup(cfg)
        parts = partitions(cfg,idx,labels)
        serve(Worker(cfg,args.id,train,parts[args.id]),args.host,args.port)

if __name__=="__main__": main()
