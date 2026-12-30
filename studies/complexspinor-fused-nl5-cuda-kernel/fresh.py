"""Independent G1 replication using the unchanged training program."""
from experiment import save
import training

def run(stage,plan,board):
    seed=int(stage)
    save('W'+stage,training.run('W'+stage,plan,board))
