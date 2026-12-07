#!/usr/bin/env python3
"""Prepare data or run the graph-attention PPO dispatch pipeline."""
from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'setup':
        if len(sys.argv) != 2:
            raise SystemExit('Usage: python gat/main.py setup')
        from gat.data import setup
        from gat.paper_baselines import acquire
        setup()
        acquire('deadlock_avoidance')
        print('Scenario data and pinned dispatcher are ready.')
    else:
        from gat.train import main as train_main
        train_main()


if __name__ == '__main__':
    main()
