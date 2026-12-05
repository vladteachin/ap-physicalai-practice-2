import argparse
import csv
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["baseline", "num_envs_2048", "box_target_strong", "qpos_strong", "learning_rate_3e-4"]
COLORS = dict(zip(ORDER, ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]))


def parse_args():
    p = argparse.ArgumentParser(description="Собирает сводную таблицу и графики mean_reward из experiments/<имя>/")
    p.add_argument("--root", default="experiments", help="Папка с результатами экспериментов")
    p.add_argument("--out", default="curves", help="Куда сохранить графики")
    return p.parse_args()


def load(root):
    rows = []
    for name in ORDER:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        with open(os.path.join(d, "mean_reward.csv")) as f:
            curve = [(int(r["iteration"]), float(r["mean_reward"])) for r in csv.DictReader(f)]
        inf = open(os.path.join(d, "inference.txt"), encoding="utf-8").read()
        res["inference_reward"] = float(re.search(r"средняя награда ([\d.]+)", inf).group(1))
        rows.append((res, curve))
    return rows


def table(rows):
    base = rows[0][0]
    b_rew = base["final_mean_reward"]
    b_sr = int(base["sr"].split("/")[0])
    lines = ["| Эксперимент | Изменения в коде | Команда запуска | mean_reward | Награда на инференсе | SR | Δ mean_reward | Δ SR | Время |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for res, _ in rows:
        sr = int(res["sr"].split("/")[0])
        change = "<br>".join(f"`{c}`" for c in res["code_changes"]) or "—"
        if res["exp_name"] == "baseline":
            d_rew, d_sr = "—", "—"
        else:
            d_rew = f"{res['final_mean_reward'] - b_rew:+.2f} ({(res['final_mean_reward'] - b_rew) / abs(b_rew) * 100:+.0f}%)"
            d_sr = f"{sr - b_sr:+d}"
        lines.append(f"| `{res['exp_name']}` | {change} | `{res['command']}` | {res['final_mean_reward']:.2f} | {res['inference_reward']:.2f} | {res['sr']} | {d_rew} | {d_sr} | {res['train_seconds'] / 60:.1f} мин |")
    return "\n".join(lines)


def plot(rows, out):
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, skip in zip(axes, [set(), {"qpos_strong"}]):
        for res, curve in rows:
            if res["exp_name"] in skip:
                continue
            ax.plot([s for s, _ in curve], [v for _, v in curve], label=res["exp_name"], linewidth=1.2,
                    color=COLORS.get(res["exp_name"]))
        ax.set_xlabel("итерация")
        ax.set_ylabel("mean_reward")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Все запуски")
    axes[1].set_title("Без qpos_strong (другой масштаб награды)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "all.png"), dpi=120)
    for res, curve in rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([s for s, _ in curve], [v for _, v in curve], color="tab:blue")
        ax.set_title(f"{res['exp_name']}: mean_reward = {res['final_mean_reward']:.2f}, SR = {res['sr']}")
        ax.set_xlabel("итерация")
        ax.set_ylabel("mean_reward")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{res['exp_name']}.png"), dpi=110)
        plt.close(fig)


def main():
    args = parse_args()
    rows = load(args.root)
    print(table(rows))
    plot(rows, args.out)


if __name__ == "__main__":
    main()
