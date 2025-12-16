import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import imageio

# Ensure Chinese labels render by specifying CJK-capable fonts and allowing minus sign
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 1) Data: 2D linearly separable synthetic dataset
# -----------------------------
def make_linearly_separable(n=120, seed=7):
    rng = np.random.default_rng(seed)
    # two Gaussian blobs
    n1 = n // 2
    n2 = n - n1
    X1 = rng.normal(loc=(-1.2, -1.0), scale=0.65, size=(n1, 2))
    X2 = rng.normal(loc=(+1.2, +1.0), scale=0.65, size=(n2, 2))
    X = np.vstack([X1, X2])
    y = np.hstack([-np.ones(n1), +np.ones(n2)])  # labels in {-1, +1}

    # small shuffle
    idx = rng.permutation(n)
    return X[idx], y[idx]


# -----------------------------
# 2) Perceptron (online) with step-by-step update
# -----------------------------
class PerceptronStepper:
    def __init__(self, X, y, lr=1.0, max_epochs=50, seed=0):
        self.X = X
        self.y = y
        self.lr = lr
        self.max_epochs = max_epochs
        self.rng = np.random.default_rng(seed)

        self.n, self.d = X.shape
        # weights include bias as w0
        self.w = self.rng.normal(scale=0.2, size=(self.d + 1,))
        self.epoch = 0
        self.i = 0
        self.step = 0
        self.converged = False
        self.step_history = []
        self.mis_history = []

        # track errors per epoch (misclassified count)
        self.current_epoch_errors = 0
        self.epoch_errors = []
        self._log_step_error()

    def _x_with_bias(self, x):
        return np.hstack([1.0, x])

    def predict_one(self, x):
        z = self.w @ self._x_with_bias(x)
        return 1.0 if z >= 0 else -1.0

    def predict_all(self):
        Xb = np.hstack([np.ones((self.n, 1)), self.X])
        z = Xb @ self.w
        return np.where(z >= 0, 1.0, -1.0)

    def decision_values(self):
        Xb = np.hstack([np.ones((self.n, 1)), self.X])
        return Xb @ self.w

    def misclassified_mask(self):
        yhat = self.predict_all()
        return (yhat != self.y)

    def step_once(self):
        """One online update step; advances sample index and epoch bookkeeping."""
        if self.converged:
            return

        # if reached max epochs, stop
        if self.epoch >= self.max_epochs:
            self.converged = False
            return

        x = self.X[self.i]
        yi = self.y[self.i]
        xbi = self._x_with_bias(x)

        yhat = 1.0 if (self.w @ xbi) >= 0 else -1.0
        # take a weight update for an incorrect output
        if yhat != yi:
            self.w = self.w + self.lr * yi * xbi
            self.current_epoch_errors += 1

        # advance
        self.i += 1
        self.step += 1
        mis = self._log_step_error()

        # early convergence check each step
        if mis == 0:
            self.epoch_errors.append(self.current_epoch_errors)
            self.converged = True
            return

        # if finished one epoch
        if self.i >= self.n:
            self.epoch_errors.append(self.current_epoch_errors)

            # check convergence: no errors in this epoch
            if self.current_epoch_errors == 0:
                self.converged = True
                return

            # next epoch
            self.epoch += 1
            self.i = 0
            self.current_epoch_errors = 0

    def reset(self):
        self.w = self.rng.normal(scale=0.2, size=(self.d + 1,))
        self.epoch = 0
        self.i = 0
        self.step = 0
        self.converged = False
        self.step_history = []
        self.mis_history = []
        self.current_epoch_errors = 0
        self.epoch_errors = []
        self._log_step_error()

    def _log_step_error(self):
        """Record misclassified count against current step for plotting."""
        mis = int(self.misclassified_mask().sum())
        self.step_history.append(self.step)
        self.mis_history.append(mis)
        return mis


# -----------------------------
# 3) Visualization App (matplotlib UI)
# -----------------------------
class PerceptronVizApp:
    def __init__(self, X, y, lr=1.0, max_epochs=10):
        self.X = X
        self.y = y
        self.model = PerceptronStepper(X, y, lr=lr, max_epochs=max_epochs, seed=3)

        # figure layout
        self.fig = plt.figure(figsize=(11, 5.8))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[12, 1.4], width_ratios=[1.25, 1])

        self.ax_boundary = self.fig.add_subplot(gs[0, 0])
        self.ax_curve = self.fig.add_subplot(gs[0, 1])

        # buttons area
        self.ax_btn_next = self.fig.add_subplot(gs[1, 0])
        self.ax_btn_play = self.fig.add_subplot(gs[1, 1])
        self.ax_btn_next.axis("off")
        self.ax_btn_play.axis("off")

        # create actual button axes inside the bottom axes
        # left bottom for Next / Reset
        ax_next = self.fig.add_axes([0.09, 0.06, 0.12, 0.06])
        ax_reset = self.fig.add_axes([0.23, 0.06, 0.12, 0.06])
        ax_record = self.fig.add_axes([0.37, 0.06, 0.16, 0.06])
        # right bottom for Play / Pause
        ax_play = self.fig.add_axes([0.62, 0.06, 0.12, 0.06])
        ax_pause = self.fig.add_axes([0.76, 0.06, 0.12, 0.06])

        self.btn_next = Button(ax_next, "单步前进")
        self.btn_reset = Button(ax_reset, "重置")
        self.btn_record = Button(ax_record, "录制 GIF")
        self.btn_play = Button(ax_play, "自动播放")
        self.btn_pause = Button(ax_pause, "暂停")

        self.btn_next.on_clicked(self.on_next)
        self.btn_reset.on_clicked(self.on_reset)
        self.btn_record.on_clicked(self.on_record)
        self.btn_play.on_clicked(self.on_play)
        self.btn_pause.on_clicked(self.on_pause)

        # timer for animation
        self.timer = self.fig.canvas.new_timer(interval=80)  # ms
        self.timer.add_callback(self.on_timer)
        self.playing = False
        # timer for recording (1 step per second)
        self.record_timer = self.fig.canvas.new_timer(interval=500)  # ms
        self.record_timer.add_callback(self.on_record_timer)
        self.recording = False
        self.record_frames = []

        # prepare plots
        self._init_boundary_plot()
        self._init_curve_plot()
        self._init_text()

        self.update_all(redraw=True)

    def _init_boundary_plot(self):
        self.ax_boundary.set_title("感知器决策边界（逐步更新）")
        self.ax_boundary.set_xlabel("特征 x1")
        self.ax_boundary.set_ylabel("特征 x2")

        # scatter points
        pos = self.y == 1
        neg = self.y == -1

        self.sc_pos = self.ax_boundary.scatter(self.X[pos, 0], self.X[pos, 1], marker="o", label="正类 (+1)")
        self.sc_neg = self.ax_boundary.scatter(self.X[neg, 0], self.X[neg, 1], marker="x", label="负类 (-1)")

        # misclassified overlay (updated each step)
        self.sc_mis = self.ax_boundary.scatter([], [], s=90, facecolors="none", edgecolors="k", linewidths=1.5, label="误分类点")

        # decision boundary line
        self.line, = self.ax_boundary.plot([], [], linewidth=2, color="#d4af37", label="决策边界")

        self.ax_boundary.legend(loc="upper left", frameon=True)

        # set limits
        pad = 0.8
        xmin, ymin = self.X.min(axis=0) - pad
        xmax, ymax = self.X.max(axis=0) + pad
        self.ax_boundary.set_xlim(xmin, xmax)
        self.ax_boundary.set_ylim(ymin, ymax)

    def _init_curve_plot(self):
        self.ax_curve.set_title("步数-误差（误分类数量）")
        self.ax_curve.set_xlabel("步数")
        self.ax_curve.set_ylabel("误差")
        self.err_line, = self.ax_curve.plot([], [], marker="o", linewidth=1.8)

        self.ax_curve.set_xlim(-0.5, 10)
        self.ax_curve.set_ylim(0.1, max(2.0, len(self.X) * 0.6))

    def _init_text(self):
        # place status text in the upper-right of the error subplot
        self.text_box_curve = self.ax_curve.text(
            0.98, 0.98, "",
            transform=self.ax_curve.transAxes,
            fontsize=11,
            va="top",
            ha="right",
            bbox=dict(boxstyle="round", alpha=0.12)
        )
        # duplicate the same text in the bottom-right of the boundary subplot
        self.text_box_boundary = self.ax_boundary.text(
            0.98, 0.02, "",
            transform=self.ax_boundary.transAxes,
            fontsize=11,
            va="bottom",
            ha="right",
            bbox=dict(boxstyle="round", alpha=0.12)
        )

    def _boundary_xy(self):
        # boundary: w0 + w1*x + w2*y = 0  -> y = -(w0 + w1*x)/w2
        w = self.model.w
        w0, w1, w2 = w[0], w[1], w[2]
        xmin, xmax = self.ax_boundary.get_xlim()

        xs = np.array([xmin, xmax])
        if abs(w2) < 1e-9:
            # vertical line: w0 + w1*x = 0 -> x = -w0/w1
            if abs(w1) < 1e-9:
                return None  # degenerate
            x0 = -w0 / w1
            return np.array([x0, x0]), np.array(self.ax_boundary.get_ylim())
        ys = -(w0 + w1 * xs) / w2
        return xs, ys

    def update_all(self, redraw=False):
        # update boundary line
        xy = self._boundary_xy()
        if xy is None:
            self.line.set_data([], [])
        else:
            xs, ys = xy
            self.line.set_data(xs, ys)

        # update misclassified points
        mis = self.model.misclassified_mask()
        Xm = self.X[mis]
        if len(Xm) == 0:
            self.sc_mis.set_offsets(np.empty((0, 2)))
        else:
            self.sc_mis.set_offsets(Xm)

        # update error curve
        steps = self.model.step_history
        errs = self.model.mis_history
        if len(errs) == 0:
            self.err_line.set_data([], [])
        else:
            # avoid zero on log scale by flooring at a small positive value
            errs_plot = np.maximum(errs, 0.1)
            self.err_line.set_data(steps, errs_plot)
            # autoscale y a bit for log scale
            ymax = max(1.5, errs_plot.max() * 1.3)
            ymin = min(0.1, errs_plot.min() * 0.7)
            xmax = max(10, steps[-1] + 1)
            self.ax_curve.set_xlim(-0.5, xmax)
            self.ax_curve.set_ylim(ymin, ymax)

        # update status text
        status = "运行中"
        if self.model.converged:
            status = "已收敛"
        elif self.model.epoch >= self.model.max_epochs:
            status = "停止（达到最大轮次）"

        current_mis = int(self.model.misclassified_mask().sum())
        text_content = (
            f"状态: {status}\n"
            f"步数: {self.model.step}\n"
            f"当前误分类数: {current_mis}\n"
            f"学习率: {self.model.lr}"
        )
        self.text_box_curve.set_text(text_content)
        self.text_box_boundary.set_text(text_content)

        if redraw:
            self.fig.canvas.draw_idle()

    # ---- UI callbacks ----
    def on_next(self, event):
        self.model.step_once()
        self.update_all(redraw=True)

    def on_reset(self, event):
        self.on_pause(event)
        if self.recording:
            self.record_timer.stop()
            self.recording = False
            self.record_frames = []
        self.model.reset()
        self.update_all(redraw=True)

    def on_play(self, event):
        if not self.playing:
            self.playing = True
            self.timer.start()

    def on_pause(self, event):
        if self.playing:
            self.playing = False
            self.timer.stop()

    def on_record(self, event):
        if self.recording:
            return
        # stop any play loop while recording
        self.on_pause(event)
        self.recording = True
        self.record_frames = []
        self._capture_frame()
        self.record_timer.start()

    def on_timer(self):
        if not self.playing:
            return
        if self.model.converged or self.model.epoch >= self.model.max_epochs:
            self.playing = False
            self.timer.stop()
            self.update_all(redraw=True)
            return

        # advance a few steps per tick for smoother animation
        for _ in range(5):
            self.model.step_once()
            if self.model.converged or self.model.epoch >= self.model.max_epochs:
                break

        self.update_all(redraw=True)

    def on_record_timer(self):
        if not self.recording:
            return
        if self.model.converged or self.model.epoch >= self.model.max_epochs:
            self._finish_recording()
            return

        self.model.step_once()
        self.update_all(redraw=True)
        self._capture_frame()

        if self.model.converged or self.model.epoch >= self.model.max_epochs:
            self._finish_recording()

    def _capture_frame(self):
        """Capture the current figure as an array for GIF building."""
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        buf = np.frombuffer(self.fig.canvas.tostring_argb(), dtype=np.uint8)
        buf.shape = (h, w, 4)
        frame = buf[:, :, [1, 2, 3, 0]].copy()  # ARGB -> RGBA
        self.record_frames.append(frame)

    def _finish_recording(self):
        self.recording = False
        self.record_timer.stop()
        if not self.record_frames:
            return
        gif_path = "perceptron_record.gif"
        try:
            # enforce 1 frame per second playback speed
            imageio.mimsave(gif_path, self.record_frames, duration=500)
            print(f"Saved recording to {gif_path}")
        except Exception as exc:
            print(f"Failed to save GIF: {exc}")


def main():
    X, y = make_linearly_separable(n=40, seed=11)
    app = PerceptronVizApp(X, y, lr=0.1)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
