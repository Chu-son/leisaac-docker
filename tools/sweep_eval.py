"""Sweep タスクの評価 (make sweep-eval) と自動生成 (make datagen)。ポリシーに N ラウンド解かせて、成功率を測る

    python /opt/tools/leisaac_run.py /opt/tools/sweep_eval.py --policy planner --rounds 30 --device cpu --enable_cameras --headless
    python /opt/tools/leisaac_run.py /opt/tools/sweep_eval.py --record --dataset_file /workspace/data/datasets/sweep.hdf5 --num_demos 50 ...
ポリシーは reset() と act(obs) -> [T, 9] (contract の LeRobot 形式の action) を持つ。T 個の action を、
それぞれ contract.SIM_STEPS_PER_FRAME step ずつ続ける。学習したポリシーも計画器も、同じ経路で評価する。
    planner: 計画器 (leisaac_ext.sweep_planner)。sim の真値を読む
    remote:  推論サーバ (tools/policy_server.py。make policy-up) につなぐ。観測 (カメラと関節の状態) だけを送り、
             action の系列の先頭 action_horizon 個を受け取る (leisaac_ext.remote)
成功は終了条件 success (10 個中 8 個以上が目標領域に入る)。時間切れ (タスクの既定は 90 秒。--time_limit で変える) は失敗。
結果は out_dir の rounds.jsonl (ラウンドごと) と summary.json に残す。view_fraction は、押し終わっていないゴミが
front カメラの水平の画角に入っていたフレームの割合 (ゴミを見失わずに動けているかの目安)。
状態の記録 (leisaac_ext.sweep_log) も常に残す: run.json (構成)、env_cfg.yaml、states/round_<番号>.npz (ラウンドの初めの
状態とランダム化の値、30fps のフレームごとの状態と action)。sweep_replay.py --eval_dir で再生でき、動画も作り直せる。
--disturb push,spill は、ラウンドごとに外乱を 1 種類加える (ラウンドの番号で順に割り当てる。leisaac_ext.disturb)。
--layout は配置の型 (sweep_floor.LAYOUTS。scatter はゴミを広く散らす)。どちらも評価用で、--record とは使えない。
--scene は評価用のシーンの変更 (sweep_floor.SCENES。暗い床、箱の色と大きさ)。--record とは使えない。
--obstacle_modes は障害物のタスクの箱の置き方を絞る (例: between だけ)。評価と --record の両方に効く。
ただし --disturb spill だけは、こぼしを拾い直すデモを作るために --record と使える (こぼしは HDF5 の再生では再現しない。
エピソードの属性 disturb に、こぼしの中身を残す)。
--videos を付けると、ラウンドごとの動画 (videos/round_<番号>_<success|failure>.mp4。front、wrist、上から見た図を
並べた 30fps の実時間) と、全ラウンドの終わりの図を並べた overview.png も残す (leisaac_ext.sweep_video)。
--record を付けると、成功したエピソードだけを HDF5 に記録する (isaaclab の RecorderManager。上流の teleop と同じ形式)。
成功が num_demos 個になるか、ラウンドが rounds (既定は num_demos の 2 倍 + 10) に達したら終わる。
障害物のタスクでは、箱に当たった成功 (contract.OBSTACLE_MOVED) も記録するが、数には入れない (変換で除く)。
--dagger (--policy remote と --record と一緒に使う) は DAgger のデータを作る。学習したポリシーの action で動かし
(chunk ごとに確率 dagger_beta で計画器の action で動かす)、各フレームで計画器が出した action を正解として
actions に記録する。実際に動かした action は executed_actions に残す。成功も失敗も、すべてのラウンドを記録する。
計画器は台車の速度の指令を自分の前の指令から加速度の上限をかけて作るので、--dagger では毎フレーム、
実際の台車の速度に合わせ直す (ポリシーが動かした後の状態から、どう立て直すかを正解にする)。
--handover T0,T1 (--policy remote と --record と一緒に使う) は、引き継ぎ型の立て直しのデモを作る。ラウンドごとに
T0〜T1 秒の一様な時刻 (np.random.default_rng([seed, ラウンド, 3])) まで学習したポリシーで動かし、その時刻の後の最初の
chunk の区切りで、計画器を reset して (内部の状態を持たずに、その場の状態から計画し直させて) 最後まで動かす。
計画器が動かした部分は、記録の action と計画器の action が一致する。引き継いだフレーム (30fps の番号) をエピソードの属性
handover_frame に、計画器が reset の後の腕の初期化 (段階 init。止まって腕を移動の姿勢へ戻す) を終えたフレームを
handover_start に残す (引き継ぐ前に終わったら、どちらも -1)。sweep_convert.py は handover_start より前を使わない
(押している途中の場面に「止まる」正解を付けないため)。障害物のタスクでは、
引き継いだ後に箱が動いた距離を obstacle_moved_handover に残し、数に入れるか (と変換で使うか) はこれで決める。
--dart_noise (--policy planner と一緒に使う) は DART のデータを作る。計画器の action に揺らぎ (DartNoise) を
足して動かし、揺らぎのない計画器の action を actions に、実際に動かした action を executed_actions に記録する。
計画器の速度の指令は、毎フレーム、揺らぎを足した指令に合わせ直す (揺らいだ状態から計画器が出す action を正解にする)。
成功したエピソードだけを記録する (--record なしでは、揺らぎの大きさを決めるために成功率だけを測る)。
--dart_noise 0 では、actions と executed_actions はビット単位で一致する。
--record では、エピソードの属性 source (planner、dart、dagger、handover) を HDF5 に残す (sweep_convert.py が読む)。
S2 の言語で目標を選ぶタスク (LeIsaac-LeKiwi-Sweep-Lang-v0。正方形が 3 つ) では、ラウンドごとに指示文
(contract.LANG_TEMPLATES[--instructions] の型に、目標領域の色を入れたもの) を作り、ポリシーに渡す。
記録しないときは対にして評価する: ラウンド r は、配置の番号 r // 3 (env.reset(seed=配置のシード) で同じ配置を作り直す) で、
r % 3 番の正方形を目標領域にする。指示文の型は配置の番号で順に回す。--record では、目標領域は一様に、型は
np.random.default_rng([seed, ラウンド, 2]) で選び、エピソードの属性 instruction と goal_color に残す。
行き先 (destination) は、ラウンドの終わりにゴミが最も多く入っていた正方形の色 (最大が DEST_MIN 個未満か、同数なら None)。
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LeIsaac-LeKiwi-Sweep-Floor-v0")
parser.add_argument("--policy", default="planner", choices=["planner", "remote"])
parser.add_argument("--policy_host", default="localhost", help="推論サーバ (--policy remote)")
parser.add_argument("--policy_port", type=int, default=5556, help="推論サーバのポート (leisaac_ext.remote.PORT)")
parser.add_argument("--policy_timeout_ms", type=int, default=15000)
parser.add_argument("--action_horizon", type=int, default=16, help="1 回の推論で実行する action の数 (--policy remote)")
parser.add_argument("--rounds", type=int, default=None, help="ラウンド数 (既定は 10。--record では上限で、既定は num_demos の 2 倍 + 10)")
parser.add_argument("--seed", type=int, default=None, help="乱数のシード (省略時は現在時刻)")
parser.add_argument("--disturb", default=None, help="外乱の種類 (カンマ区切り。push, spill。ラウンドの番号で順に割り当てる)")
parser.add_argument("--layout", default="default", help="配置の型 (sweep_floor.LAYOUTS)")
parser.add_argument("--scene", default="default", help="評価用のシーンの変更 (sweep_floor.SCENES。床の色、箱の色と大きさ)")
parser.add_argument("--obstacle_modes", default=None,
                    help="障害物のタスクの箱の置き方 (カンマ区切り。between, side)。省略時はタスクの既定 (両方から一様)。評価と記録の両方に効く")
parser.add_argument("--randomize", default=None, help="追加のランダム化の項目 (カンマ区切り。all ですべて。省略時はタスクの既定)")
parser.add_argument("--out_dir", default=None,
                    help="結果の保存先 (省略時は /workspace/data/sweep/eval/<日時>。--record では <dataset_file から .hdf5 を除いたもの>.datagen)")
parser.add_argument("--record", action="store_true", help="成功したエピソードを dataset_file に記録する (自動生成)")
parser.add_argument("--dataset_file", default=None, help="記録先の HDF5 (--record。既にあれば止める)")
parser.add_argument("--num_demos", type=int, default=50, help="記録する成功エピソードの数 (--record)")
parser.add_argument("--dagger", action="store_true", help="DAgger のデータを作る (--policy remote と --record と一緒に使う)")
parser.add_argument("--dagger_beta", type=float, default=0.0, help="--dagger で、chunk ごとに計画器の action で動かす確率")
parser.add_argument("--handover", default=None,
                    help="引き継ぎ型の立て直しのデモ。T0,T1 (秒) の一様な時刻に、学習したポリシーから計画器に引き継ぐ (--policy remote と --record と一緒に使う)")
parser.add_argument("--dart_noise", type=float, default=None,
                    help="DART の揺らぎの大きさ (台車の並進の速度の標準偏差、m/s。--policy planner と一緒に使う)")
parser.add_argument("--via_overshoot", type=float, default=0.0,
                    help="計画器が中継点へ押す掃きを、決めた位置よりこれだけ (m) 先まで押す (押しすぎに強い手本かの評価。--record とは使えない)")
parser.add_argument("--instructions", default="train", choices=["train", "paraphrase"],
                    help="言語のタスクの指示文の型 (contract.LANG_TEMPLATES。paraphrase は学習に使わない言い換え。評価だけ)")
parser.add_argument("--time_limit", type=float, default=None, help="1 ラウンドの制限時間 (秒。省略時はタスクの既定の 90 秒)")
parser.add_argument("--videos", action="store_true", help="ラウンドごとの動画と overview.png を out_dir に残す")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

import collections
import json
import math
import os
import time

import cv2
import gymnasium as gym
import numpy as np
import torch
from isaaclab.envs.mdp.recorders.recorders_cfg import PreStepActionsRecorderCfg
from isaaclab.managers import DatasetExportMode, RecorderTerm
from isaaclab_tasks.utils import parse_env_cfg

import leisaac  # noqa: F401
from leisaac_ext import broom, contract, disturb, remote, sweep_floor, sweep_log, sweep_mdp, sweep_planner, sweep_video

# 言語のタスクの行き先: ゴミがこの個数以上入った正方形のうち、最も多いもの
DEST_MIN = 3
# 対にした評価で、ラウンドの初めに同じ配置で reset する回数 (前の場面の残像を消す)
PAIRED_RESETS = 24
# ラウンドの初めに、物理を進めずに描き直す回数。reset は 1 回だけ描くので、最初の画像に前の場面が残る (RTX の描画が
# 前のフレームを蓄積する)。datagen の記録 (reset を重ねると記録が壊れる) を含め、すべてのラウンドで描き直す (2026-11-05)
SETTLE_RENDERS = 24
OBSTACLE_MOVED = contract.OBSTACLE_MOVED


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """成功率 k / n の 95% 信頼区間 (Wilson)"""
    if not n:
        return [0.0, 0.0]
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [round(center - half, 3), round(center + half, 3)]


class DartNoise:
    """DART の揺らぎ。OU 過程 n (時定数 TAU 秒、定常の標準偏差を指定する) を sim の action (9 次元) に足す。
    大きさは、台車の並進の速度に scale (m/s)、回転の速度に scale * ANG_PER_LIN (rad/s)、アームの 5 関節に scale * ARM_PER_LIN (rad)。
    グリッパ (箒を握る) には足さない。
    - アーム: n をそのまま足す。
    - 台車: n の増分 (前のフレームとの差) を足す。計画器は次の指令を、揺らぎを足した指令から加速度の上限をかけて作るので、
      ずれは計画器が直すまで残る (直さなければ、ずれは n と同じになる)。n をそのまま足すと、ずれが毎フレーム積み重なる。
    計画器が止まっている段階 (QUIET_PHASES) と、開始位置に着く手前 (計画器は 1cm 以内で止まってから穂を下ろす) では 0 にする
    (過程は進める)。乱数は numpy (np.random.default_rng([seed, ラウンド, 1])) だけを使う。torch の乱数を使わないので、
    配置は揺らぎなしと同じになる"""

    TAU = 0.5
    ANG_PER_LIN = 2.0
    ARM_PER_LIN = 0.5
    QUIET_PHASES = ("init", "lower", "idle")

    def __init__(self, scale: float, dt: float = 1.0 / contract.FPS):
        self.std = np.zeros(9)
        self.std[:5] = scale * self.ARM_PER_LIN
        self.std[6:8] = scale
        self.std[8] = scale * self.ANG_PER_LIN
        self.decay = math.exp(-dt / self.TAU)

    def reset(self, seed: int, round_index: int) -> None:
        self.rng = np.random.default_rng([seed, round_index, 1])
        self.x = self.rng.standard_normal(9) * self.std

    def sample(self, quiet: bool) -> np.ndarray:
        prev = self.x
        self.x = self.decay * self.x + math.sqrt(1 - self.decay**2) * self.std * self.rng.standard_normal(9)
        out = self.x.copy()
        out[6:9] = self.x[6:9] - prev[6:9]
        return np.zeros(9) if quiet else out


class PlannerPolicy:
    """計画器を、ポリシーのインタフェースで包む。観測の代わりに sim の真値を読む。
    noise (DartNoise) を渡すと、揺らぎを足した action を返し、揺らぎのない action を clean_action に残す"""

    def __init__(self, env, noise: "DartNoise | None" = None, overshoot: float = 0.0):
        self.env = env
        self.poses = sweep_planner.calibrate_arm(env)
        self.planner = sweep_planner.SweepPlanner(self.poses, overshoot=overshoot)
        self.noise = noise
        self.clean_action = None

    def reset(self) -> None:
        self.planner.reset()

    def observe(self, obs, steps: int) -> None:
        pass

    def act(self, obs) -> np.ndarray:
        state = sweep_planner.read_state(self.env)
        p = self.planner
        quiet = p.phase in DartNoise.QUIET_PHASES or (
            p.phase == "travel" and len(p.route) == 1 and np.linalg.norm(p.route[0] - state.base) < sweep_planner.LOOK_NEAR)
        action = self.planner.act(state)
        joint_pos = obs["joint_pos"][0].cpu().numpy().astype(np.float64)
        if self.noise is not None:
            self.clean_action = contract.to_lerobot(joint_pos, np.zeros_like(joint_pos), action)[1]
            action = action + self.noise.sample(quiet)
            # 次の指令は、揺らぎを足した指令から加速度の上限をかけて作る (実際に動かした速度から立て直す)
            self.planner.vel = action[6:9].copy()
        return contract.to_lerobot(joint_pos, np.zeros_like(joint_pos), action)[1][None]

    def info(self) -> dict:
        return {"passes": self.planner.passes, "phase": self.planner.phase}


class RemotePolicy:
    """推論サーバのポリシー。学習データと同じ形 (contract.to_lerobot の state と、[240, 320, 3] uint8 の画像) で観測を送る"""

    def __init__(self, host: str, port: int, timeout_ms: int, horizon: int, seed: int):
        self.client = remote.PolicyClient(host, port, timeout_ms)
        self.server = self.client.call("ping")[0]
        assert horizon <= self.server["max_horizon"], (
            f"ACTION_HORIZON={horizon} は、このポリシーが一度に出せる数 ({self.server['max_horizon']}) を超えている")
        self.horizon = horizon
        self.task = contract.INSTRUCTION  # 言語のタスクでは、ラウンドごとに指示文に替える
        # 目標の番号を入れたポリシー (S2g) は、指示文の代わりに、指示した色の one-hot を受け取る。ラウンドごとに色を入れる
        self.uses_goal = contract.GOAL_KEY in self.server.get("input_features", ())
        self.goal_color = None
        self.n_obs_steps = self.server["n_obs_steps"]
        self.history = collections.deque(maxlen=self.n_obs_steps)
        self.seed, self.round = seed, 0

    def reset(self) -> None:
        # 推論で乱数を使うポリシーのために、ラウンドごとのシードを渡す
        self.client.call("reset", seed=int(np.random.SeedSequence([self.seed, self.round]).generate_state(1)[0]))
        self.round += 1
        self.infer_ms = []
        self.history.clear()

    def observe(self, obs, steps: int) -> None:
        """フレームの頭 (学習データの 1 フレームと同じ時点) の観測を、1 フレームにつき 1 回だけ受け取る。学習では連続したフレームを
        見ているので、chunk の区切りごとではなく、毎フレーム受け取る"""
        joint_pos = obs["joint_pos"][0].cpu().numpy().astype(np.float64)
        joint_vel = obs["joint_vel"][0].cpu().numpy().astype(np.float64)
        state, _ = contract.to_lerobot(joint_pos, joint_vel, np.zeros(len(contract.ACTION_NAMES)))
        arrays = {"observation.state": state}
        if self.uses_goal:
            arrays[contract.GOAL_KEY] = contract.goal_onehot(self.goal_color)
        for cam in contract.CAMERAS:
            image = obs[cam][0].cpu().numpy()
            assert image.shape == contract.IMAGE_SHAPE and image.dtype == np.uint8, f"{cam}: {image.shape} {image.dtype}"
            arrays[f"observation.images.{cam}"] = image.copy()
        assert not self.history or steps - self.history[-1][0] == contract.SIM_STEPS_PER_FRAME, "観測が連続したフレームになっていない"
        self.history.append((steps, arrays))

    def act(self, obs) -> np.ndarray:
        frames = [arrays for _, arrays in self.history]
        if self.n_obs_steps == 1:
            arrays = frames[0]
        else:
            # ラウンドの最初は、足りない分を最初のフレームで埋める (学習のデータの読み出しと lerobot の populate_queues と同じ)
            frames = [frames[0]] * (self.n_obs_steps - len(frames)) + frames
            arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        header, out = self.client.call("act", arrays, task=self.task, robot_type="lekiwi_client",
                                       horizon=self.horizon)
        self.infer_ms.append(header["infer_ms"])
        return out["action"]

    def info(self) -> dict:
        return {"chunks": len(self.infer_ms), "infer_ms": round(float(np.mean(self.infer_ms)), 1) if self.infer_ms else None}


def settle_render(env) -> dict:
    """物理を進めずに SETTLE_RENDERS 回描き直し、観測を作り直す (前の場面の残像を消す)。記録の最初のフレームは
    env.obs_buf から取られる (step の前) ので、ここで作り直した観測が記録される。物理の状態と乱数は変えない"""
    for _ in range(SETTLE_RENDERS):
        env.sim.render()
    for cam in contract.CAMERAS:
        env.scene[cam]._is_outdated[:] = True  # 次に data を読むとき、描き直した画像を取り込む
    env.obs_buf = env.observation_manager.compute()
    return env.obs_buf


class ExpertActionsRecorder(RecorderTerm):
    """--dagger、--dart_noise: actions に、実際に動かした action ではなく、計画器の (揺らぎのない) action (env.expert_action) を記録する"""

    def record_pre_step(self):
        return "actions", self._env.expert_action


class ExecutedActionsRecorder(RecorderTerm):
    """--dagger、--dart_noise: 実際に動かした action を executed_actions に記録する"""

    def record_pre_step(self):
        return "executed_actions", self._env.action_manager.action


_BASE_IDX = [contract.SIM_JOINT_NAMES.index(j) for j in ("base_x", "base_y", "base_theta")]


def pending_in_view(state: sweep_planner.SweepState) -> bool | None:
    """押し終わっていない (目標領域の外の) ゴミのどれかが、front カメラの水平の画角に入っているか (なければ None)。
    上下の画角と、穂に隠れるかどうかは見ない"""
    pending = ~sweep_planner.in_target(state.debris, state.target)
    if not pending.any():
        return None
    cam_x, cam_y = sweep_floor.FRONT_CAMERA_XY
    camera = state.base + cam_x * sweep_planner.right_of(state.theta) + cam_y * sweep_planner.forward_of(state.theta)
    bearing = [sweep_planner.wrap(sweep_planner.heading_of(d - camera) - state.theta) for d in state.debris[pending]]
    return min(abs(b) for b in bearing) < sweep_floor.FRONT_HALF_FOV
seed = args.seed if args.seed is not None else int(time.time())
if args.dagger:
    assert args.policy == "remote" and args.record, "--dagger は --policy remote と --record と一緒に使う"
handover = [float(x) for x in args.handover.split(",")] if args.handover else None
if handover:
    assert args.policy == "remote" and args.record and not args.dagger, "--handover は --policy remote と --record と一緒に使う (--dagger とは使えない)"
    assert len(handover) == 2 and 0 <= handover[0] <= handover[1], "--handover は T0,T1 (0 <= T0 <= T1、秒)"
disturb_kinds = [k for k in (args.disturb or "").split(",") if k]
assert not set(disturb_kinds) - set(disturb.KINDS), f"--disturb は {disturb.KINDS} から選ぶ"
assert args.layout in sweep_floor.LAYOUTS, f"--layout は {sorted(sweep_floor.LAYOUTS)} から選ぶ"
obstacle_modes = tuple(m for m in (args.obstacle_modes or "").split(",") if m) or None
assert not (obstacle_modes and set(obstacle_modes) - set(sweep_mdp.OBSTACLE_MODES)), f"--obstacle_modes は {sweep_mdp.OBSTACLE_MODES} から選ぶ"
dart = args.dart_noise is not None
if dart:
    assert args.policy == "planner" and args.dart_noise >= 0, "--dart_noise (0 以上) は --policy planner と一緒に使う"
assert not (args.record and args.layout != "default"), "--layout は --record と一緒に使えない"
assert not (args.record and args.scene != "default"), "--scene は --record と一緒に使えない"
assert not (args.via_overshoot and (args.record or args.policy != "planner")), "--via_overshoot は計画器の評価だけで使う"
assert not (args.record and disturb_kinds and (disturb_kinds != ["spill"] or args.dagger)), \
    "--record と一緒に使える外乱は spill だけ (--dagger とは使えない)"
source = "dagger" if args.dagger else "handover" if handover else "dart" if dart else "planner"
assert not (args.record and args.instructions != "train"), "--record では学習用の指示文 (--instructions train) だけを使う"
if args.record:
    assert args.dataset_file and args.dataset_file.endswith(".hdf5"), "--record には --dataset_file (.hdf5) が要る"
    # isaaclab の HDF5 の書き出しは、既存のファイルを上書きする
    assert not os.path.exists(args.dataset_file), f"{args.dataset_file} は既にある"
    dataset_stem = os.path.splitext(args.dataset_file)[0]
    out_dir = args.out_dir or f"{dataset_stem}.datagen"
    max_rounds = args.rounds if args.rounds is not None else (10 if args.dagger else 2 * args.num_demos + 10)
else:
    out_dir = args.out_dir or f"/workspace/data/sweep/eval/{time.strftime('%Y%m%d-%H%M%S')}"
    max_rounds = args.rounds if args.rounds is not None else 10
os.makedirs(out_dir, exist_ok=True)

cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
cfg.use_teleop_device("lekiwi-leader")
if args.record:
    # タスクの既定の記録項目 (上流の ActionStateRecorderManagerCfg: 初期状態、各 step の action、観測、状態)。
    # 終了条件 success が成り立って終わったエピソードだけを書き出す
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    cfg.recorders.dataset_export_dir_path = os.path.dirname(args.dataset_file)
    cfg.recorders.dataset_filename = os.path.basename(dataset_stem)
    if args.dagger or dart:
        cfg.recorders.record_pre_step_actions = PreStepActionsRecorderCfg(class_type=ExpertActionsRecorder)
        cfg.recorders.record_pre_step_executed_actions = PreStepActionsRecorderCfg(class_type=ExecutedActionsRecorder)
else:
    cfg.recorders = None
cfg.seed = seed
if args.time_limit is not None:
    cfg.episode_length_s = args.time_limit
cfg.events.reset_layout.params.update(sweep_floor.LAYOUTS[args.layout])
sweep_floor.apply_scene(cfg, args.scene)
if obstacle_modes:
    assert cfg.events.reset_layout.params.get("obstacle"), "--obstacle_modes は障害物のタスクだけで使う"
    cfg.events.reset_layout.params["obstacle_modes"] = obstacle_modes
if args.randomize is not None:
    names = sweep_floor.ALL_RANDOMIZATION if args.randomize == "all" else [n for n in args.randomize.split(",") if n]
    cfg.set_randomization(names)
env = gym.make(args.task, cfg=cfg).unwrapped
# 言語のタスク (正方形が複数) か。正方形は target が先 (sweep_log.square_names)
squares = sweep_log.square_names(env)
lang = len(squares) > 1
color_names = list(sweep_floor.SQUARE_COLORS)
assert tuple(color_names) == contract.GOAL_COLORS, f"contract.GOAL_COLORS {contract.GOAL_COLORS} が正方形の色 {color_names} と違う"
paired = lang and not args.record
# 障害物のタスク (S3a) か
obstacle = sweep_floor.OBSTACLE_NAME in env.scene.rigid_objects
templates = contract.LANG_TEMPLATES[args.instructions]
assert not paired or max_rounds % len(squares) == 0, f"対にした評価のラウンドの数は {len(squares)} の倍数にする"


def layout_seed(layout_index: int) -> int:
    """対にした評価で、配置 layout_index を作り直すときの env.reset のシード"""
    return int(np.random.SeedSequence([seed, layout_index]).generate_state(1)[0])
# 計画器の IK (calibrate_arm) は関節の状態を書き換える。その後の reset で元に戻る
env.reset()
if args.policy == "planner":
    policy = PlannerPolicy(env, DartNoise(args.dart_noise) if dart else None, overshoot=args.via_overshoot)
    print(f"policy=planner seed={seed} dart_noise={args.dart_noise} brush tip (base frame)={policy.poses.tip.round(3).tolist()}", flush=True)
else:
    policy = RemotePolicy(args.policy_host, args.policy_port, args.policy_timeout_ms, args.action_horizon, seed)
    print(f"policy=remote seed={seed} action_horizon={args.action_horizon} server={policy.server}", flush=True)
    assert lang or not policy.uses_goal, f"指示した色を入力にするポリシー ({contract.GOAL_KEY}) は、言語のタスクでだけ評価できる"
expert = PlannerPolicy(env) if args.dagger or handover else None
policy_info = {"type": args.policy}
if args.policy == "remote":
    policy_info.update(server=policy.server, action_horizon=args.action_horizon)
for name, p in (("planner", policy if args.policy == "planner" else None), ("expert", expert)):
    if p is not None:
        policy_info[name] = {"arm_heights": list(p.poses.heights), "arm_q": p.poses.q.round(6).tolist(),
                             "brush_tip": p.poses.tip.round(6).tolist(), "arm_travel": p.poses.travel.round(6).tolist(),
                             "params": vars(p.planner.params), "phases": list(sweep_planner.PHASES)}
sweep_log.write_run(out_dir, env, {"task": args.task, "seed": seed, "args": vars(args), "policy": policy_info,
                                   "contract": {"fps": contract.FPS, "sim_steps_per_frame": contract.SIM_STEPS_PER_FRAME,
                                                "sim_joint_names": list(contract.SIM_JOINT_NAMES),
                                                # sim の action (frame/action) の並び (lekiwi-leader の構成)
                                                "sim_action": [*contract.ARM_JOINTS, "base_vx_world", "base_vy_world", "base_vtheta"],
                                                "action_names": list(contract.ACTION_NAMES), "cameras": list(contract.CAMERAS),
                                                "instruction": list(templates) if lang else contract.INSTRUCTION},
                                   "lang": {"squares": squares, "colors": sweep_floor.SQUARE_COLORS, "instructions": args.instructions,
                                            "paired": paired, "dest_min": DEST_MIN} if lang else None,
                                   "task_constants": {"target_half": sweep_mdp.TARGET_HALF, "success_count": sweep_mdp.SUCCESS_COUNT,
                                                      "in_target_max_z": sweep_mdp.IN_TARGET_MAX_Z}})
round_log = sweep_log.RoundLog(env)
disturb_ctx = disturb.Context(env, sweep_mdp.DEBRIS_NAMES, sweep_mdp.TARGET_NAME, sweep_mdp.TARGET_HALF,
                              sweep_floor.FRONT_CAMERA_XY, sweep_floor.FRONT_HALF_FOV, broom.HEAD_CENTER)
rng = np.random.default_rng(seed)
# 2 ラウンド目からは、前のラウンドの終わりの自動リセットが返した観測から始める。env.reset() を重ねると、
# 記録中のエピソード (初期状態だけ) が、前のラウンドの success の値 (リセットでは消えない) で書き出される
obs, _ = env.reset()
if args.dagger:
    # 失敗したラウンドも書き出す。ここまでの reset の、初期状態だけのエピソードは書き出さないように、
    # 成功だけを書き出す設定で env を作り、ここで切り替える (書き出すかは、書き出すときの設定で決まる)
    env.recorder_manager.cfg.dataset_export_mode = DatasetExportMode.EXPORT_ALL
    # 書き出さなかったエピソードも、書き出した数に数えられるので、ここまでの数を差し引く
    exported_before = env.recorder_manager.exported_successful_episode_count + env.recorder_manager.exported_failed_episode_count

results = []
start = time.time()
n_ok = 0
n_clean = 0  # 成功して、箱に当たらなかったラウンド (障害物のタスクの datagen は、これが num_demos になるまで続ける)
maps = []
if args.videos:
    os.makedirs(f"{out_dir}/videos", exist_ok=True)
with open(f"{out_dir}/rounds.jsonl", "w") as log:
    for r in range(max_rounds):
        if args.record and not args.dagger and n_clean >= args.num_demos:
            break
        lang_info = {}
        if lang:
            if paired:
                env.sweep_goal_override = r % len(squares)
                # 同じシードで PAIRED_RESETS 回 reset する。reset の後の画像には、前の場面の残像が残る (RTX の描画が前のフレームを
                # 蓄積し、reset は 1 回だけ描画する) ので、同じ場面を重ねて描き、指示だけが違うラウンドの最初の画像をそろえる
                for _ in range(PAIRED_RESETS):
                    obs, _ = env.reset(seed=layout_seed(r // len(squares)))
                template = (r // len(squares)) % len(templates)
                lang_info["layout_index"] = r // len(squares)
            else:
                template = int(np.random.default_rng([seed, r, 2]).integers(len(templates)))
            # 正方形の色 (target、distractor の順) と、目標領域にした正方形の番号 (配置の中の番号)
            square_colors = [color_names[c] for c in env.sweep_squares["colors"]]
            instruction = templates[template].format(color=square_colors[0])
            lang_info.update(instruction=instruction, goal_color=square_colors[0], goal_square=env.sweep_squares["goal"],
                             template=template)
            if args.policy == "remote":
                policy.task, policy.goal_color = instruction, square_colors[0]
        obs = settle_render(env)
        policy.reset()
        if dart:
            policy.noise.reset(seed, r)
        if expert:
            expert.reset()
        t0, steps, success, done = time.time(), 0, False, False
        # 引き継ぐ時刻 (秒) と、引き継いだフレームの番号 (まだなら -1)
        handover_s = float(np.random.default_rng([seed, r, 3]).uniform(*handover)) if handover else None
        handover_frame = handover_start = -1
        count = int(sweep_mdp.debris_in_target(env)[0].sum())
        # 台車の中心から最も近いゴミまでの距離の、ラウンド中の最小値。台車の外形の半径
        # (sweep_planner.BASE_RADIUS) より小さければ、ゴミに当たったか、台車の下にくぐらせている
        base_min_dist = math.inf
        # 障害物のタスク (S3a): 箱が最初の位置から動いた距離の最大と、台車の中心から箱の外形までの距離の最小
        obstacle_info = {}
        if obstacle:
            box_start = env.scene[sweep_floor.OBSTACLE_NAME].data.root_pos_w[0, :2].clone()
            obstacle_info = {"obstacle_mode": env.sweep_obstacle["mode"], "obstacle_moved": 0.0, "base_obstacle_min_dist": math.inf}
            if handover:
                obstacle_info["obstacle_moved_handover"] = 0.0
        # 押し終わっていないゴミが front カメラの画角に入っていたフレームの数と、押し終わっていないゴミがあったフレームの数
        view_frames, pending_frames = 0, 0
        # 使った配置の違反の値 (0 なら配置の条件をすべて満たす。sweep_mdp.reset_layout)
        layout_violation = round(float(getattr(env, "sweep_layout_violation", 0.0)), 4)
        dist = disturb.RoundDisturbance(disturb_kinds[r % len(disturb_kinds)], seed, r, contract.FPS) if disturb_kinds else None
        disturb_ctx.begin_round()
        round_log.begin()
        if args.videos:
            video = sweep_video.VideoWriter(f"{out_dir}/videos/round_{r:03d}.mp4")
            debris_start, base_path = sweep_planner.read_state(env).debris, []
        while not done:
            if handover and handover_frame < 0 and steps * env.step_dt >= handover_s:
                # 計画器に引き継ぐ。計画器は内部の状態を持たずに始め、速度の指令は実際の台車の速度から始める
                handover_frame = steps // contract.SIM_STEPS_PER_FRAME
                expert.reset()
                expert.planner.vel = obs["policy"]["joint_vel"][0].cpu().numpy().astype(np.float64)[_BASE_IDX]
                if obstacle:
                    box_handover = env.scene[sweep_floor.OBSTACLE_NAME].data.root_pos_w[0, :2].clone()
            if handover_frame >= 0 and handover_start < 0 and expert.planner.phase != "init":
                handover_start = steps // contract.SIM_STEPS_PER_FRAME
            policy.observe(obs["policy"], steps)
            # 引き継いだ後は、計画器が 1 フレームずつ action を出す
            chunk = expert.act(obs["policy"]) if handover_frame >= 0 else policy.act(obs["policy"])
            use_expert = args.dagger and rng.random() < args.dagger_beta
            for k, a in enumerate(chunk):
                if k > 0:  # k = 0 のフレームの観測は、chunk を求める前に渡している
                    policy.observe(obs["policy"], steps)
                joint_pos = obs["policy"]["joint_pos"][0].cpu().numpy().astype(np.float64)
                sim_action = torch.tensor(contract.from_lerobot_action(a, joint_pos), device=env.device)[None]
                if args.dagger:
                    # 計画器の速度の指令を、実際の台車の速度 (ワールド座標系) に合わせてから、正解の action を求める
                    expert.planner.vel = obs["policy"]["joint_vel"][0].cpu().numpy().astype(np.float64)[_BASE_IDX]
                    expert_action = torch.tensor(expert.planner.act(sweep_planner.read_state(env)), dtype=torch.float32,
                                                 device=env.device)[None]
                    env.expert_action = expert_action
                    if use_expert:
                        sim_action = expert_action
                elif dart:
                    # 揺らぎのない計画器の action を、実際に動かす action と同じ経路で sim の action にする
                    env.expert_action = torch.tensor(contract.from_lerobot_action(policy.clean_action, joint_pos), dtype=torch.float32,
                                                    device=env.device)[None]
                if dist:
                    # フレームの境目 (記録と step の前) で外乱を加える
                    dist.step(steps // contract.SIM_STEPS_PER_FRAME, disturb_ctx)
                for sub in range(contract.SIM_STEPS_PER_FRAME):
                    # step の後は自動でリセットされるので、終わる前の個数を残しておく
                    inside = sweep_mdp.debris_in_target(env)[0]
                    count = int(inside.sum())
                    if lang:
                        square_counts = [count] + [int(sweep_mdp.debris_in_target(env, n)[0].sum()) for n in squares[1:]]
                    state = sweep_planner.read_state(env)
                    base_min_dist = min(base_min_dist, float(np.linalg.norm(state.debris - state.base, axis=-1).min()))
                    if obstacle:
                        moved = float((env.scene[sweep_floor.OBSTACLE_NAME].data.root_pos_w[0, :2] - box_start).norm())
                        obstacle_info["obstacle_moved"] = max(obstacle_info["obstacle_moved"], moved)
                        if handover_frame >= 0:
                            moved = float((env.scene[sweep_floor.OBSTACLE_NAME].data.root_pos_w[0, :2] - box_handover).norm())
                            obstacle_info["obstacle_moved_handover"] = max(obstacle_info["obstacle_moved_handover"], moved)
                        obstacle_info["base_obstacle_min_dist"] = min(
                            obstacle_info["base_obstacle_min_dist"], float(np.linalg.norm(state.obstacles - state.base, axis=-1).min()))
                    if steps % contract.SIM_STEPS_PER_FRAME == 0:
                        in_view = pending_in_view(state)
                        if in_view is not None:
                            view_frames += in_view
                            pending_frames += 1
                        extra = {"expert_action": env.expert_action[0]} if args.dagger or dart else {}
                        if args.policy == "planner":  # 計画器の段階 (sweep_planner.PHASES の番号)
                            extra["planner_phase"] = np.int8(sweep_planner.PHASES.index(policy.planner.phase))
                        # in_view: 押し終わっていないゴミが front の画角に入っているか (1/0。押し終わっていなければ -1)
                        round_log.add(steps, sim_action[0], inside=inside, in_view=np.int8(-1 if in_view is None else in_view),
                                      chunk_start=k == 0 and sub == 0, **extra)
                    if args.videos and steps % contract.SIM_STEPS_PER_FRAME == 0:
                        # 観測 (カメラ) は、この step を実行する前の状態のもの。図も同じ時点の真値で描く
                        base_path.append(state.base)
                        last = (state.debris, debris_start, inside.cpu().numpy(), state.target, np.array(base_path), state.theta)
                        map_img = sweep_video.draw_map(*last, f"#{r} t={steps * env.step_dt:4.1f}s in={count}", obstacles=state.obstacles)
                        video.write(*(obs["policy"][cam][0].cpu().numpy() for cam in contract.CAMERAS), map_img)
                    obs, _, terminated, truncated, _ = env.step(sim_action)
                    steps += 1
                    if terminated[0] or truncated[0]:
                        success, done = bool(env.termination_manager.get_term("success")[0]), True
                        break
                if done:
                    break
        if success:
            count = max(count, sweep_mdp.SUCCESS_COUNT)
        if lang:
            square_counts[0] = count
            top = max(square_counts)
            dest = square_colors[square_counts.index(top)] if top >= DEST_MIN and square_counts.count(top) == 1 else None
            lang_info.update(square_counts=dict(zip(square_colors, square_counts)), destination=dest,
                             correct=dest == square_colors[0])
        if args.videos:
            video.close()
            os.rename(video.path, f"{out_dir}/videos/round_{r:03d}_{'success' if success else 'failure'}.mp4")
            # 最後に描いたフレームの状態に、ラウンドの結果を書き添える (自動リセットの後は、終わりの状態を読めない)
            maps.append(sweep_video.draw_map(*last, f"#{r} {'S' if success else 'F'} {steps * env.step_dt:.1f}s in={count}",
                                             obstacles=state.obstacles))
        disturb_info = dist.info if dist else {}
        round_log.save(f"{out_dir}/states/round_{r:03d}.npz",
                       {"round": r, "success": success, "in_target": count, "steps": steps, "seed": seed,
                        "layout": args.layout, "layout_violation": layout_violation, **disturb_info, **obstacle_info,
                        **({"handover_s": handover_s, "handover_frame": handover_frame, "handover_start": handover_start} if handover else {}),
                        **{k: v for k, v in lang_info.items() if k != "square_counts"}})
        result = {"round": r, "success": success, "in_target": count, "sim_time": round(steps * env.step_dt, 2),
                  "base_min_dist": round(base_min_dist, 3), "view_fraction": round(view_frames / max(pending_frames, 1), 3),
                  "layout_violation": layout_violation, **disturb_info, **lang_info,
                  **({"handover_s": round(handover_s, 2), "handover_frame": handover_frame, "handover_start": handover_start} if handover else {}),
                  **{k: round(v, 3) if isinstance(v, float) else v for k, v in obstacle_info.items()},
                  "states": f"states/round_{r:03d}.npz", "wall_time": round(time.time() - t0, 1), **policy.info()}
        n_ok += success
        if handover:
            # 引き継いで、計画器が成功させたものだけを数える。箱は引き継いだ後に動いたかで見る
            n_clean += success and handover_start >= 0 and not (obstacle and obstacle_info["obstacle_moved_handover"] >= OBSTACLE_MOVED)
        else:
            n_clean += success and not (obstacle and obstacle_info["obstacle_moved"] >= OBSTACLE_MOVED)
        if args.dagger:
            # すべてのラウンドを記録する (HDF5 の demo_<ラウンドの番号>)
            exported = (env.recorder_manager.exported_successful_episode_count
                        + env.recorder_manager.exported_failed_episode_count - exported_before)
            assert exported == r + 1, f"記録したエピソードの数 ({exported}) がラウンドの数 ({r + 1}) と合わない"
            result["episode"] = r
        elif args.record:
            # 記録したエピソードの番号 (HDF5 の demo_<番号>)。失敗したラウンドは記録しない
            exported = env.recorder_manager.exported_successful_episode_count
            assert exported == n_ok, f"記録したエピソードの数 ({exported}) が成功の数 ({n_ok}) と合わない"
            result["episode"] = n_ok - 1 if success else None
        if args.record and result["episode"] is not None:
            # エピソードの属性に、作り方 (sweep_convert.py が読む) と外乱を残す。書き出し中の HDF5 に書く
            group = env.recorder_manager._dataset_file_handler._hdf5_data_group[f"demo_{result['episode']}"]
            group.attrs["source"] = source
            group.attrs["round"] = r
            if dart:
                group.attrs["dart_noise"] = args.dart_noise
            if dist:
                group.attrs["disturb"] = json.dumps(dist.info)
            if obstacle:
                group.attrs["obstacle_moved"] = obstacle_info["obstacle_moved"]
            if handover:
                group.attrs["handover_frame"] = handover_frame
                group.attrs["handover_start"] = handover_start
                group.attrs["handover_s"] = handover_s
                if obstacle:
                    group.attrs["obstacle_moved_handover"] = obstacle_info["obstacle_moved_handover"]
            if lang:
                group.attrs["instruction"] = lang_info["instruction"]
                group.attrs["goal_color"] = lang_info["goal_color"]
        results.append(result)
        log.write(json.dumps(result) + "\n")
        log.flush()
        print(f"round {r}: {'success' if success else 'failure'} in_target={count} sim_time={result['sim_time']}s "
              f"base_min_dist={result['base_min_dist']:.3f}m view={result['view_fraction']:.2f} " + " ".join(f"{k}={v}" for k, v in policy.info().items())
              + (f" disturb={dist.kind}{'' if dist.info['disturb_applied'] else '(not applied)'}" if dist else "")
              + (f" goal={lang_info['goal_color']} dest={lang_info['destination']} counts={lang_info['square_counts']}" if lang else "")
              + f" ({n_ok}/{len(results)})", flush=True)

n, n_ok = len(results), sum(x["success"] for x in results)
p = n_ok / max(n, 1)
summary = {"task": args.task, "policy": args.policy, "seed": seed, "rounds": n, "success": n_ok,
           "success_rate": round(p, 3), "ci95": wilson(n_ok, n),
           "mean_in_target": round(float(np.mean([x["in_target"] for x in results])), 2) if n else 0.0,
           "mean_sim_time_success": round(float(np.mean([x["sim_time"] for x in results if x["success"]])), 2) if n_ok else None,
           # 台車がゴミに当たった (台車の中心から最も近いゴミまでが、外形の半径未満の) ラウンドの数
           "base_contact_rounds": sum(x["base_min_dist"] < sweep_planner.BASE_RADIUS for x in results),
           # 押し終わっていないゴミが front カメラの画角に入っていたフレームの割合 (ラウンドの平均)
           "mean_view_fraction": round(float(np.mean([x["view_fraction"] for x in results])), 3) if n else None,
           "time_limit": cfg.episode_length_s, "wall_time": round(time.time() - start, 1), "device": args.device,
           "layout": args.layout, "layout_violation_rounds": sum(x["layout_violation"] > 0 for x in results),
           "disturb": disturb_kinds, "obstacle_modes": list(obstacle_modes) if obstacle_modes else None}
for kind in disturb_kinds:
    rows = [x for x in results if x["disturb"] == kind]
    # 種類ごとの [成功, ラウンド, 外乱が起きたラウンド]
    summary[f"disturb_{kind}"] = [sum(x["success"] for x in rows), len(rows), sum(x["disturb_applied"] for x in rows)]
if lang:
    n_correct = sum(x["correct"] for x in results)
    summary.update(instructions=args.instructions, paired=paired, correct=n_correct,
                   correct_rate=round(n_correct / max(n, 1), 3), correct_ci95=wilson(n_correct, n),
                   destination_none=sum(x["destination"] is None for x in results))
    if paired:
        # 配置ごとの、指示どおりの行き先になった数 (0〜正方形の数) の分布
        per_layout = {}
        for x in results:
            per_layout[x["layout_index"]] = per_layout.get(x["layout_index"], 0) + x["correct"]
        summary["correct_per_layout"] = [list(per_layout.values()).count(c) for c in range(len(squares) + 1)]
if obstacle:
    # 箱が OBSTACLE_MOVED 以上動いたラウンド (台車、アーム、穂のどれかが当たった) の数と、型ごとの [成功, ラウンド]
    summary["obstacle_contact_rounds"] = sum(x["obstacle_moved"] >= OBSTACLE_MOVED for x in results)
    for mode in sweep_mdp.OBSTACLE_MODES:
        rows = [x for x in results if x["obstacle_mode"] == mode]
        summary[f"obstacle_{mode}"] = [sum(x["success"] for x in rows), len(rows)]
if args.policy == "remote":
    # ping は、ここまでの推論サーバの VRAM のピークも返す
    summary.update(action_horizon=args.action_horizon, server=policy.client.call("ping")[0])
if args.record:
    summary.update(dataset_file=args.dataset_file, num_demos=n if args.dagger else n_ok, num_clean=n_clean,
                   dataset_bytes=os.path.getsize(args.dataset_file) if os.path.exists(args.dataset_file) else 0)
if args.record:
    summary.update(source=source)
if args.dagger:
    summary.update(dagger=True, dagger_beta=args.dagger_beta)
if dart:
    summary.update(dart_noise=args.dart_noise)
if handover:
    # 引き継ぐ前にポリシーだけで終わったラウンドと、引き継いだ後に計画器が成功したラウンドの数
    summary.update(handover=handover, handover_none=sum(x["handover_start"] < 0 for x in results),
                   handover_success=sum(x["success"] and x["handover_start"] >= 0 for x in results))
if args.via_overshoot:
    summary.update(via_overshoot=args.via_overshoot)
if maps:
    cv2.imwrite(f"{out_dir}/overview.png", cv2.cvtColor(sweep_video.overview(maps), cv2.COLOR_RGB2BGR))
with open(f"{out_dir}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"SWEEP {'DAGGER' if args.dagger else 'HANDOVER' if handover else 'DATAGEN' if args.record else 'EVAL'} {n_ok}/{n} ({p:.0%}, 95% CI {summary['ci95'][0]:.0%}-{summary['ci95'][1]:.0%}) "
      f"policy={args.policy} seed={seed} -> {out_dir}", flush=True)
env.close()
app.close()
