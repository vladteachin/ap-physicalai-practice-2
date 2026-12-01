import argparse
import glob
import json
import os
import re
import subprocess
import sys


def parse_args():
    p = argparse.ArgumentParser(
        description="Полный цикл эксперимента: train.py -> inference.py (10 эпизодов, видео) -> "
                    "logs/<name>/result.json и mean_reward.csv. Остальные аргументы передаются в train.py."
    )
    p.add_argument("name", help="Имя эксперимента (--exp_name)")
    p.add_argument("--skip_train", action="store_true", help="Не обучать, только инференс по готовым логам")
    p.add_argument("--episodes", type=int, default=10, help="Эпизодов на инференсе (default: 10)")
    return p.parse_known_args()


def stream(cmd, log_path, every=50):
    print("$", " ".join(cmd), flush=True)
    with open(log_path, "w") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in proc.stdout:
            f.write(line)
            m = re.search(r"Learning iteration (\d+)/(\d+)", line)
            if m and int(m.group(1)) % every == 0:
                print(line.strip(), flush=True)
            elif not m and re.search(r"Эпизод|Итого|завершено|Error|Traceback|learning_rate:|reward_config", line):
                print(line.rstrip(), flush=True)
        proc.wait()
    return proc.returncode


def last_checkpoint(log_dir):
    ckpts = glob.glob(f"{log_dir}/model_*.pt")
    return max(ckpts, key=lambda p: int(re.findall(r"model_(\d+)\.pt", p)[0]))


def mean_reward_curve(log_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    acc.Reload()
    return [(e.step, e.value) for e in acc.Scalars("Train/mean_reward")]


def main():
    args, train_args = parse_args()
    log_dir = f"logs/{args.name}"
    os.makedirs(log_dir, exist_ok=True)
    command = " ".join(["python3", "train.py", "--exp_name", args.name, *train_args])
    if not args.skip_train:
        code = stream([sys.executable, "train.py", "--exp_name", args.name, *train_args], f"{log_dir}/train_log.txt")
        if code != 0:
            sys.exit(f"train.py завершился с кодом {code}")
    ckpt = last_checkpoint(log_dir)
    stream([sys.executable, "inference.py", "--checkpoint", ckpt, "--episodes", str(args.episodes),
            "--record", f"{log_dir}/{args.name}.mp4"], f"{log_dir}/inference.txt")
    curve = mean_reward_curve(log_dir)
    with open(f"{log_dir}/mean_reward.csv", "w") as f:
        f.write("iteration,mean_reward\n")
        f.writelines(f"{s},{v}\n" for s, v in curve)
    inf = open(f"{log_dir}/inference.txt", encoding="utf-8").read()
    sr = re.search(r"success rate = (\d+)/(\d+)", inf)
    gr = re.search(r"захватов (\d+)/(\d+)", inf)
    summary = json.load(open(f"{log_dir}/summary.json", encoding="utf-8"))
    result = {
        "exp_name": args.name,
        "command": command,
        "code_changes": summary["code_changes"],
        "final_mean_reward": round(curve[-1][1], 2),
        "sr": f"{sr.group(1)}/{sr.group(2)}",
        "grasps": f"{gr.group(1)}/{gr.group(2)}",
        "checkpoint": os.path.basename(ckpt),
        "train_seconds": summary["train_seconds"],
    }
    with open(f"{log_dir}/result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
