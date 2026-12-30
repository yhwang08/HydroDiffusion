import time
import torch
from collections import defaultdict


class RuntimeProfiler:
    def __init__(self, use_cuda=True):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.times = defaultdict(float)
        self.counts = defaultdict(int)
        self.metadata = {}  # non-numeric values stored separately

    def _sync(self):
        if self.use_cuda:
            torch.cuda.synchronize()

    def start(self):
        self._sync()
        return time.perf_counter()

    def stop(self, key, t0):
        self._sync()
        dt = time.perf_counter() - t0
        self.times[key] += dt
        self.counts[key] += 1
        return dt

    def record(self, key, value):
        """Record an arbitrary value — numeric values are accumulated, strings are metadata."""
        if isinstance(value, (int, float)):
            self.times[key] += value
            self.counts[key] += 1
        else:
            self.metadata[key] = value

    def merge(self, times_dict):
        """
        Safely merge an external times dict (e.g. from blk.forward_profiled).
        Numeric values are accumulated; non-numeric go to metadata.
        """
        for k, v in times_dict.items():
            if isinstance(v, (int, float)):
                self.times[k] += v
                self.counts[k] += 1
            else:
                self.metadata[k] = v

    def summary(self):
        total = self.times.get("total", 0.0)
        out = {}
        for k in self.times:
            v = self.times[k]
            out[k] = {
                "seconds": v,
                "calls": self.counts[k],
                "avg_per_call": v / max(self.counts[k], 1),
                "percent_total": 100.0 * v / total if total > 0 else 0.0,
            }
        # Append metadata at the end for visibility
        for k, v in self.metadata.items():
            out[k] = {"value": v}
        return out
        
    def reset(self):
        """Clear all accumulated data between runs."""
        self.times.clear()
        self.counts.clear()
        self.metadata.clear()

    def report(self, title='', skip_keys=None):
        """Print a formatted table sorted by total time, descending."""
        skip = set(skip_keys or [])
        total_s = self.times.get('total', max(self.times.values(), default=1.0))
        rows = sorted(
            [(k, v) for k, v in self.times.items() if k not in skip],
            key=lambda x: -x[1]
        )
        width = max((len(k) for k, _ in rows), default=10) + 2
        sep = '─' * (width + 48)
        print(f'\n{sep}')
        if title:
            print(f'  {title}')
        print(f'  {"Component":<{width}} {"total(ms)":>10} {"calls":>6} {"avg(ms)":>10} {"% total":>8}')
        print(sep)
        for k, v in rows:
            n    = max(self.counts[k], 1)
            pct  = 100.0 * v / total_s if total_s > 0 else 0.0
            print(f'  {k:<{width}} {v*1000:>10.2f} {n:>6} {v*1000/n:>10.3f} {pct:>7.1f}%')
        print(sep + '\n')
    
    def plot(self, title='', save_path=None, skip_keys=None, top_n=15):
        """Horizontal bar chart of timing breakdown, saved to save_path."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    
        skip = set(skip_keys or ['total'])
        items = sorted(
            [(k, v) for k, v in self.times.items() if k not in skip],
            key=lambda x: x[1]          # ascending so longest bar is at top
        )[-top_n:]
    
        labels = [k for k, _ in items]
        vals   = [v * 1000 for _, v in items]   # ms
    
        fig, ax = plt.subplots(figsize=(9, max(4, len(labels) * 0.45)))
        bars = ax.barh(labels, vals, color='#1976D2', zorder=3)
        ax.set_xlabel('Total time (ms)', fontsize=10)
        ax.set_title(title or 'Runtime breakdown', fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3, zorder=0)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height()/2,
                    f'{v:.1f}', va='center', fontsize=8)
        plt.tight_layout()
        out = save_path or 'runtime_profile.png'
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'[profiler] plot saved → {out}')
        
    @staticmethod
    def compare_from_csv(csv_a, label_a, csv_b, label_b,
                         save_path='runtime_comparison.png'):
        """
        Load two profile CSVs produced by evaluate_generic.py and plot a
        side-by-side breakdown.  Run both models with profile_runtime=True
        first, then call this once to generate the comparison figure.
    
        Usage:
            RuntimeProfiler.compare_from_csv(
                'decoder_only_ssm_runtime_profile_ddim10.csv',  'SSM',
                'decoder_only_lstm_runtime_profile_ddim10.csv', 'LSTM',
                save_path='compare_ssm_lstm.png'
            )
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import pandas as pd
    
        da = pd.read_csv(csv_a)
        db = pd.read_csv(csv_b)
    
        # ── component ordering, most interesting first ──────────────────────
        SSM_ORDER = [
            's4d_fft_conv',             # FFT of input u — parallel but expensive
            's4d_kernel_fft',           # kernel recompute — slow during training
            'forward_ssm_resnorm_total',# residual + batchnorm
            'forward_input_proj',       # linear projection
            'forward_time_bias',        # time embedding MLP
            'forward_feature_build',    # feature build
            'forward_head',             # output head
            'update',                   # DDIM update
            'forward',                  # total forward (all DDIM steps)
            'total',                    # overall
        ]
        LSTM_ORDER = [
            'lstm_past_encode',         # sequential LSTM on 365-step past
            'lstm_future_decode',       # sequential LSTM on 8-step future
            'lstm_time_embedding',      # time embedding MLP
            'lstm_feature_build',       # feature build
            'lstm_head',                # output head
            'update',                   # DDIM update
            'forward',                  # total forward
            'total',                    # overall
        ]
    
        def get_ms(df, key):
            row = df[df['component'] == key]
            return float(row['seconds'].values[0]) * 1000.0 if len(row) else 0.0
    
        def build_bars(df, order):
            labels, vals = [], []
            for k in order:
                v = get_ms(df, k)
                if v > 0:
                    labels.append(k)
                    vals.append(v)
            return labels, vals
    
        ssm_labels,  ssm_vals  = build_bars(da, SSM_ORDER)
        lstm_labels, lstm_vals = build_bars(db, LSTM_ORDER)
    
        SSM_COL  = '#1565C0'
        LSTM_COL = '#E65100'
        GRAY     = '#BDBDBD'
    
        fig, axes = plt.subplots(1, 3, figsize=(16, max(5, max(len(ssm_labels),
                                                               len(lstm_labels)) * 0.5)))
        fig.suptitle(f'Runtime comparison: {label_a} vs {label_b}',
                     fontsize=12, fontweight='bold')
    
        # ── panel 1: overall total time bar ─────────────────────────────────
        ax = axes[0]
        totals = [get_ms(da, 'total'), get_ms(db, 'total')]
        bars   = ax.bar([label_a, label_b], totals,
                        color=[SSM_COL, LSTM_COL], width=0.5, zorder=3)
        ax.set_title('Total DDIM sampling time', fontsize=10)
        ax.set_ylabel('ms')
        ax.set_ylim(0, max(totals) * 1.3)
        ax.grid(axis='y', alpha=0.3, zorder=0)
        ratio = totals[0] / totals[1] if totals[1] > 0 else float('nan')
        ax.text(0.5, 0.93,
                f'{label_a} is {ratio:.1f}× {"slower" if ratio>1 else "faster"}',
                transform=ax.transAxes, ha='center', fontsize=9,
                style='italic', color='#555')
        for bar, v in zip(bars, totals):
            ax.text(bar.get_x() + bar.get_width()/2, v + max(totals)*0.02,
                    f'{v:.0f}ms', ha='center', fontsize=9, fontweight='bold')
    
        # ── panel 2: SSM breakdown ───────────────────────────────────────────
        ax = axes[1]
        if ssm_vals:
            y = list(range(len(ssm_vals)))
            ax.barh(y, ssm_vals, color=SSM_COL, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels(ssm_labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel('ms (all DDIM steps)', fontsize=9)
            ax.set_title(f'{label_a} breakdown', fontsize=10)
            ax.grid(axis='x', alpha=0.3, zorder=0)
            mx = max(ssm_vals)
            for yi, v in zip(y, ssm_vals):
                ax.text(v + mx*0.02, yi, f'{v:.1f}', va='center', fontsize=7)
    
        # ── panel 3: LSTM breakdown ──────────────────────────────────────────
        ax = axes[2]
        if lstm_vals:
            y = list(range(len(lstm_vals)))
            ax.barh(y, lstm_vals, color=LSTM_COL, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels(lstm_labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel('ms (all DDIM steps)', fontsize=9)
            ax.set_title(f'{label_b} breakdown', fontsize=10)
            ax.grid(axis='x', alpha=0.3, zorder=0)
            # match x-axis scale to SSM panel for direct visual comparison
            if ssm_vals:
                ax.set_xlim(0, axes[1].get_xlim()[1])
            mx = max(lstm_vals)
            for yi, v in zip(y, lstm_vals):
                ax.text(v + mx*0.02, yi, f'{v:.1f}', va='center', fontsize=7)
    
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'[profiler] comparison figure saved → {save_path}')