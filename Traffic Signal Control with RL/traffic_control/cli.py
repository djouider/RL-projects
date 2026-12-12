"""Command line entry point for training and fair-seed comparisons."""
import argparse, json
from pathlib import Path
from .env import TrafficEnv, EnvConfig
from .agents import train_dqn, train_ppo, DQNAgent, PPOAgent
from .controllers import FixedTimeController, ActuatedController
from .runner import evaluate, save_results
from .visualization import save_training_plot, save_rollout_gif

class LearnedController:
    def __init__(self, agent): self.agent=agent
    def act(self, env):
        result=self.agent.act(env._obs(), deterministic=True) if isinstance(self.agent,PPOAgent) else self.agent.act(env._obs())
        return result[0] if isinstance(result,tuple) else result

def main():
    parser=argparse.ArgumentParser(prog='traffic-control', description='Train and compare adaptive traffic controllers')
    sub=parser.add_subparsers(dest='command', required=True)
    train=sub.add_parser('train', help='Train a DQN, Double DQN, or PPO policy')
    train.add_argument('--algorithm',choices=['dqn','double-dqn','ppo'],default='double-dqn'); train.add_argument('--episodes',type=int,default=100)
    train.add_argument('--horizon',type=int,default=900); train.add_argument('--seed',type=int,default=7); train.add_argument('--output',default='outputs/model.pt')
    train.add_argument('--plot-output',default='outputs/training_progress.svg'); train.add_argument('--gif-output',default='outputs/policy_rollout.gif')
    train.add_argument('--no-gif',action='store_true',help='Skip the final policy animation')
    compare=sub.add_parser('compare',help='Compare fixed-time and actuated baselines on matching seeds')
    compare.add_argument('--episodes',type=int,default=5); compare.add_argument('--horizon',type=int,default=900); compare.add_argument('--seed',type=int,default=100); compare.add_argument('--output',default='outputs/comparison.csv')
    evaluate_cmd=sub.add_parser('evaluate',help='Evaluate a saved policy')
    evaluate_cmd.add_argument('--algorithm',choices=['dqn','double-dqn','ppo'],default='double-dqn'); evaluate_cmd.add_argument('--model',required=True)
    evaluate_cmd.add_argument('--episodes',type=int,default=5); evaluate_cmd.add_argument('--horizon',type=int,default=900); evaluate_cmd.add_argument('--seed',type=int,default=100); evaluate_cmd.add_argument('--output',default='outputs/evaluation.csv')
    args=parser.parse_args()
    cfg=EnvConfig(horizon=getattr(args,'horizon',900))
    factory=lambda seed: TrafficEnv(cfg,seed=seed)
    if args.command=='train':
        env=factory(args.seed)
        losses=[]
        def report_episode(number, history, loss):
            if loss is not None: losses.append(loss)
            save_training_plot(history,args.plot_output,losses)
            recent=sum(history[-10:])/min(10,len(history))
            loss_text=f" | loss {loss:.4f}" if loss is not None else ""
            print(f"Episode {number:>4}/{args.episodes} | return {history[-1]:>10.1f} | 10-episode mean {recent:>10.1f}{loss_text}",flush=True)
        if args.algorithm=='ppo': agent,history=train_ppo(env,args.episodes,args.seed,on_episode=report_episode)
        else: agent,history=train_dqn(env,args.episodes,args.algorithm=='double-dqn',args.seed,on_episode=report_episode)
        output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); agent.save(output)
        gif_frames=None
        if not args.no_gif:
            gif_frames=save_rollout_gif(agent,factory(args.seed+10000),args.gif_output,seed=args.seed+10000)
        print(json.dumps({"algorithm":args.algorithm,"episodes":len(history),"last_10_mean_return":sum(history[-10:])/min(10,len(history)),"model":str(output),"training_plot":args.plot_output,"policy_gif":None if args.no_gif else args.gif_output,"gif_frames":gif_frames},indent=2))
        return
    seeds=range(args.seed,args.seed+args.episodes)
    if args.command=='compare':
        controllers={"fixed_time":lambda env:FixedTimeController(),"actuated":lambda env:ActuatedController()}
        all_rows=[]
        for name,make in controllers.items():
            rows=evaluate(factory,make,args.episodes,seeds)
            for row in rows: row['controller']=name
            all_rows.extend(rows)
        output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
        import csv
        with output.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
        summary={name:save_results([r for r in all_rows if r['controller']==name], output.with_name(output.stem+'_'+name+'.csv')) for name in controllers}
    else:
        agent=(PPOAgent() if args.algorithm=='ppo' else DQNAgent(double=args.algorithm=='double-dqn'))
        agent.load(args.model); rows=evaluate(factory,lambda env:LearnedController(agent),args.episodes,seeds)
        summary=save_results(rows,args.output)
    print(json.dumps({"results":str(args.output),"summary":summary},indent=2))

if __name__=='__main__': main()
