"""
analysis.py
Payment Trends Dashboard — End-to-end analysis pipeline.

Pipeline:
  1. Load & clean raw CSV
  2. Load into SQLite and run SQL aggregations
  3. Pandas transformations for time-series and funnel data
  4. Generate 5 publication-quality Matplotlib dashboards
"""

import sqlite3
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import rcParams
import seaborn as sns

# ---------------------------------------------------------------------------
# Global style configuration
# ---------------------------------------------------------------------------
rcParams['font.family']       = 'DejaVu Sans'
rcParams['axes.spines.top']   = False
rcParams['axes.spines.right'] = False
rcParams['figure.dpi']        = 150

PALETTE = {
    'primary':    '#0A2342',
    'accent':     '#2CA5A5',
    'highlight':  '#E84545',
    'neutral':    '#8899A6',
    'light_bg':   '#F4F7FB',
    'green':      '#27AE60',
    'amber':      '#F39C12',
    'blue_light': '#4A90D9',
    'methods':    ['#0A2342', '#2CA5A5', '#4A90D9', '#27AE60', '#F39C12'],
}

METHOD_COLORS = {
    'UPI':         PALETTE['methods'][0],
    'Credit Card': PALETTE['methods'][1],
    'Debit Card':  PALETTE['methods'][2],
    'Net Banking': PALETTE['methods'][3],
    'Wallet':      PALETTE['methods'][4],
}

# ---------------------------------------------------------------------------
# Step 1 — Load & clean
# ---------------------------------------------------------------------------
print("Loading and cleaning data...")
df = pd.read_csv('transactions.csv')
print(f"  Raw shape      : {df.shape}")

df['timestamp']   = pd.to_datetime(df['timestamp'])
df['hour']        = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.day_name()
df['week']        = df['timestamp'].dt.isocalendar().week.astype(int)
df['month']       = df['timestamp'].dt.month
df['month_name']  = df['timestamp'].dt.strftime('%b')
df['date']        = df['timestamp'].dt.date

df = df.drop_duplicates(subset='transaction_id')
df = df[df['amount'] >= 0]

print(f"  Clean shape    : {df.shape}")
print(f"  Date range     : {df['timestamp'].min().date()} — {df['timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# Step 2 — SQL aggregations via SQLite
# ---------------------------------------------------------------------------
print("\nRunning SQL aggregations...")
conn = sqlite3.connect('payments.db')
df.to_sql('transactions', conn, if_exists='replace', index=False)

SQL_QUERIES = {
    "payment_method_summary": """
        SELECT
            payment_method,
            COUNT(*)                                                           AS total_transactions,
            SUM(CASE WHEN status = 'success'   THEN 1 ELSE 0 END)            AS successful,
            SUM(CASE WHEN status = 'failed'    THEN 1 ELSE 0 END)            AS failed,
            SUM(CASE WHEN status = 'abandoned' THEN 1 ELSE 0 END)            AS abandoned,
            ROUND(100.0 * SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                  / COUNT(*), 2)                                               AS success_rate_pct,
            ROUND(AVG(CASE WHEN status = 'success' THEN amount END), 2)       AS avg_order_value
        FROM transactions
        GROUP BY payment_method
        ORDER BY total_transactions DESC
    """,
    "hourly_volume": """
        SELECT
            hour,
            COUNT(*)                                                    AS transactions,
            ROUND(AVG(CASE WHEN status='success' THEN amount END), 2)  AS avg_amount
        FROM transactions
        GROUP BY hour
        ORDER BY hour
    """,
    "regional_breakdown": """
        SELECT
            region,
            payment_method,
            COUNT(*) AS txn_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY region), 2) AS share_pct
        FROM transactions
        WHERE status = 'success'
        GROUP BY region, payment_method
        ORDER BY region, txn_count DESC
    """,
    "weekly_upi": """
        SELECT
            week,
            COUNT(*) AS upi_transactions,
            ROUND(AVG(amount), 2) AS avg_amount
        FROM transactions
        WHERE payment_method = 'UPI'
          AND status = 'success'
        GROUP BY week
        ORDER BY week
    """,
    "failure_by_method_hour": """
        SELECT
            hour,
            payment_method,
            SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failures
        FROM transactions
        GROUP BY hour, payment_method
    """,
}

results = {name: pd.read_sql(sql, conn) for name, sql in SQL_QUERIES.items()}
conn.close()

for name, res in results.items():
    print(f"  {name:35s}: {len(res)} rows")

# ---------------------------------------------------------------------------
# Step 3 — Derived pandas aggregations
# ---------------------------------------------------------------------------
DAY_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Heatmap: transactions by hour x day_of_week
heatmap_df = (
    df[df['status'] == 'success']
    .groupby(['hour', 'day_of_week'])
    .size()
    .unstack('day_of_week', fill_value=0)
    .reindex(columns=DAY_ORDER)
)

# Funnel: simulate realistic funnel from total unique users
total_users   = df['user_id'].nunique()
page_visits   = int(total_users * 2.8)
add_to_cart   = int(page_visits  * 0.61)
checkout_start= int(add_to_cart  * 0.68)
pay_attempt   = int(checkout_start * 0.78)
pay_success   = int(df[df['status'] == 'success']['user_id'].nunique())

funnel = pd.DataFrame({
    'stage': ['Page Visit', 'Add to Cart', 'Checkout Start', 'Payment Attempt', 'Payment Success'],
    'users':  [page_visits, add_to_cart, checkout_start, pay_attempt, pay_success],
})
funnel['drop_from_prev'] = funnel['users'].pct_change().mul(-100).round(1)

# Regional dominant method
regional_dominant = (
    results['regional_breakdown']
    .sort_values('share_pct', ascending=False)
    .groupby('region')
    .first()
    .reset_index()[['region', 'payment_method', 'share_pct']]
)

# UPI weekly — smoothed
upi_weekly = results['weekly_upi'].copy()
upi_weekly['smoothed'] = upi_weekly['upi_transactions'].rolling(3, center=True).mean()

print("\nDerived aggregations complete.")

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def style_axis(ax, title='', xlabel='', ylabel='', grid_axis='y'):
    ax.set_title(title, fontsize=13, fontweight='bold', color=PALETTE['primary'], pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color=PALETTE['neutral'], labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, color=PALETTE['neutral'], labelpad=6)
    ax.tick_params(colors=PALETTE['neutral'], labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color='#E0E6EF', linewidth=0.7, linestyle='--', alpha=0.8)
        ax.set_axisbelow(True)


def watermark(fig, text='Manasa N M | Payment Trends Dashboard | 2026'):
    fig.text(0.99, 0.01, text, ha='right', va='bottom',
             fontsize=7, color=PALETTE['neutral'], alpha=0.6)


# ===========================================================================
# DASHBOARD 1 — Payment Method Distribution
# ===========================================================================
print("\nBuilding Dashboard 1 — Payment Method Distribution...")

summary = results['payment_method_summary']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(PALETTE['light_bg'])
fig.suptitle('Payment Method Distribution & Success Rates',
             fontsize=16, fontweight='bold', color=PALETTE['primary'], y=1.01)

# Bar chart — transaction volume
ax1 = axes[0]
ax1.set_facecolor('white')
colors = [METHOD_COLORS[m] for m in summary['payment_method']]
bars = ax1.bar(summary['payment_method'], summary['total_transactions'],
               color=colors, width=0.6, zorder=3)
for bar, val in zip(bars, summary['total_transactions']):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 180,
             f'{val:,}', ha='center', va='bottom',
             fontsize=9, fontweight='bold', color=PALETTE['primary'])
style_axis(ax1, title='Transaction Volume by Payment Method',
           xlabel='Payment Method', ylabel='Number of Transactions')
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Horizontal bar — success rate
ax2 = axes[1]
ax2.set_facecolor('white')
order = summary.sort_values('success_rate_pct')
bar_colors = [PALETTE['green'] if r >= 90 else PALETTE['amber'] if r >= 85
              else PALETTE['highlight'] for r in order['success_rate_pct']]
hbars = ax2.barh(order['payment_method'], order['success_rate_pct'],
                 color=bar_colors, height=0.55, zorder=3)
for hbar, val in zip(hbars, order['success_rate_pct']):
    ax2.text(val + 0.3, hbar.get_y() + hbar.get_height() / 2,
             f'{val:.1f}%', va='center', fontsize=9,
             fontweight='bold', color=PALETTE['primary'])
ax2.set_xlim(70, 100)
style_axis(ax2, title='Success Rate by Payment Method',
           xlabel='Success Rate (%)', ylabel='', grid_axis='x')
ax2.axvline(90, color=PALETTE['highlight'], linewidth=1, linestyle=':', alpha=0.6, zorder=2)
ax2.text(90.2, -0.6, '90% target', fontsize=8, color=PALETTE['highlight'])

for ax in axes:
    for spine in ax.spines.values():
        spine.set_visible(False)

plt.tight_layout(pad=2.0)
watermark(fig)
plt.savefig('dashboard_1_payment_methods.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['light_bg'])
plt.close()
print("  Saved: dashboard_1_payment_methods.png")


# ===========================================================================
# DASHBOARD 2 — UPI Growth Over Time
# ===========================================================================
print("Building Dashboard 2 — UPI Growth Over Time...")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})
fig.patch.set_facecolor(PALETTE['light_bg'])
fig.suptitle('UPI Transaction Growth — Weekly Trend (Jan – Dec 2023)',
             fontsize=16, fontweight='bold', color=PALETTE['primary'])

ax_main = axes[0]
ax_main.set_facecolor('white')

x = upi_weekly['week']
y = upi_weekly['upi_transactions']
y_smooth = upi_weekly['smoothed']

ax_main.fill_between(x, y, alpha=0.12, color=PALETTE['accent'])
ax_main.plot(x, y, color=PALETTE['accent'], linewidth=1.2, alpha=0.5, zorder=2)
ax_main.plot(x, y_smooth, color=PALETTE['primary'], linewidth=2.5, zorder=3, label='3-week moving average')

# Annotate peak week
peak_idx = y.idxmax()
ax_main.annotate(
    f"Peak: Wk {upi_weekly.loc[peak_idx, 'week']} — {y[peak_idx]:,} txns",
    xy=(upi_weekly.loc[peak_idx, 'week'], y[peak_idx]),
    xytext=(upi_weekly.loc[peak_idx, 'week'] - 6, y[peak_idx] + 30),
    arrowprops=dict(arrowstyle='->', color=PALETTE['highlight'], lw=1.5),
    fontsize=9, color=PALETTE['highlight'], fontweight='bold'
)

# Trend line
valid = y_smooth.notna()
z = np.polyfit(x[valid], y_smooth[valid], 1)
p = np.poly1d(z)
ax_main.plot(x, p(x), '--', color=PALETTE['highlight'], linewidth=1.5,
             alpha=0.7, label=f'Linear trend (+{z[0]:.1f} txns/week)')

style_axis(ax_main, ylabel='Weekly UPI Transactions', grid_axis='y')
ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax_main.legend(fontsize=9, framealpha=0.8)

# Monthly avg bar strip
ax_bar = axes[1]
ax_bar.set_facecolor('white')
upi_monthly = df[df['payment_method'] == 'UPI'].groupby('month').size().reset_index(name='count')
bar_c = [PALETTE['accent'] if i < 6 else PALETTE['primary'] for i in range(12)]
ax_bar.bar(upi_monthly['month'], upi_monthly['count'], color=bar_c, width=0.7)
ax_bar.set_xticks(range(1, 13))
ax_bar.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'], fontsize=9)
style_axis(ax_bar, ylabel='Monthly Volume', grid_axis='y')
ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x/1000):.0f}K'))

for ax in axes:
    for spine in ax.spines.values():
        spine.set_visible(False)

plt.tight_layout(pad=2.0)
watermark(fig)
plt.savefig('dashboard_2_upi_growth.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['light_bg'])
plt.close()
print("  Saved: dashboard_2_upi_growth.png")


# ===========================================================================
# DASHBOARD 3 — Checkout Funnel Drop-off Analysis
# ===========================================================================
print("Building Dashboard 3 — Checkout Funnel...")

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
fig.patch.set_facecolor(PALETTE['light_bg'])
fig.suptitle('Checkout Funnel — Drop-off Analysis',
             fontsize=16, fontweight='bold', color=PALETTE['primary'])

STAGE_COLORS = ['#0A2342', '#1B4F8A', '#2CA5A5', '#4DC2A7', '#27AE60']

ax_funnel = axes[0]
ax_funnel.set_facecolor('white')
stages_rev = funnel['stage'][::-1].tolist()
users_rev  = funnel['users'][::-1].tolist()
colors_rev = STAGE_COLORS[::-1]

hbars = ax_funnel.barh(stages_rev, users_rev,
                        color=colors_rev, height=0.6, zorder=3)

for i, (hbar, stage, val) in enumerate(zip(hbars, stages_rev, users_rev)):
    ax_funnel.text(val + max(users_rev) * 0.01,
                   hbar.get_y() + hbar.get_height() / 2,
                   f'{val:,}', va='center', fontsize=9.5,
                   fontweight='bold', color=PALETTE['primary'])

# Drop-off annotations
for i in range(1, len(funnel)):
    drop = funnel.loc[i, 'drop_from_prev']
    if not pd.isna(drop):
        y_pos = len(funnel) - 1 - i
        ax_funnel.text(max(users_rev) * 0.55, y_pos + 0.5,
                       f'{drop:.1f}% drop',
                       fontsize=8.5, color=PALETTE['highlight'],
                       fontweight='bold')

ax_funnel.set_xlim(0, max(users_rev) * 1.22)
style_axis(ax_funnel, title='Funnel — User Volume per Stage',
           xlabel='Users', grid_axis='x')

# Conversion rate waterfall
ax_conv = axes[1]
ax_conv.set_facecolor('white')
overall_conv = (funnel.loc[4, 'users'] / funnel.loc[0, 'users']) * 100
stage_conv   = [(funnel.loc[i, 'users'] / funnel.loc[i-1, 'users']) * 100
                for i in range(1, len(funnel))]
stage_labels = ['Visit→Cart', 'Cart→Checkout', 'Checkout→Attempt', 'Attempt→Success']
bar_colors   = [PALETTE['green'] if r >= 70 else PALETTE['amber'] if r >= 55
                else PALETTE['highlight'] for r in stage_conv]

vbars = ax_conv.bar(stage_labels, stage_conv, color=bar_colors, width=0.55, zorder=3)
for vbar, val in zip(vbars, stage_conv):
    ax_conv.text(vbar.get_x() + vbar.get_width() / 2,
                 vbar.get_height() + 0.8,
                 f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=9.5, fontweight='bold', color=PALETTE['primary'])

ax_conv.set_ylim(0, 105)
ax_conv.axhline(overall_conv, color=PALETTE['neutral'], linestyle='--',
                linewidth=1.2, alpha=0.7)
ax_conv.text(3.45, overall_conv + 1.5,
             f'Overall\n{overall_conv:.1f}%', fontsize=8, color=PALETTE['neutral'])
style_axis(ax_conv, title='Step-by-step Conversion Rate',
           xlabel='Funnel Transition', ylabel='Conversion Rate (%)')
ax_conv.tick_params(axis='x', labelsize=8)

for ax in axes:
    for spine in ax.spines.values():
        spine.set_visible(False)

plt.tight_layout(pad=2.0)
watermark(fig)
plt.savefig('dashboard_3_funnel.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['light_bg'])
plt.close()
print("  Saved: dashboard_3_funnel.png")


# ===========================================================================
# DASHBOARD 4 — Transaction Volume Heatmap (Hour x Day)
# ===========================================================================
print("Building Dashboard 4 — Transaction Heatmap...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(PALETTE['light_bg'])
fig.suptitle('Transaction Volume Heatmap — Hour of Day vs Day of Week',
             fontsize=16, fontweight='bold', color=PALETTE['primary'])

ax_heat = axes[0]
ax_heat.set_facecolor('white')
sns.heatmap(
    heatmap_df,
    ax=ax_heat,
    cmap='Blues',
    linewidths=0.4,
    linecolor='#E8EEF5',
    annot=False,
    fmt='d',
    cbar_kws={'shrink': 0.8, 'label': 'Transactions'},
)
ax_heat.set_title('Successful Transactions by Hour & Day',
                  fontsize=12, fontweight='bold', color=PALETTE['primary'])
ax_heat.set_xlabel('Day of Week', fontsize=10, color=PALETTE['neutral'])
ax_heat.set_ylabel('Hour of Day (24h)', fontsize=10, color=PALETTE['neutral'])
ax_heat.tick_params(labelsize=8, colors=PALETTE['neutral'])

# Hourly aggregate bar
ax_hourly = axes[1]
ax_hourly.set_facecolor('white')
hourly = df[df['status'] == 'success'].groupby('hour').size().reset_index(name='count')
bar_hues = [PALETTE['primary'] if h < 9 or h > 22 else
            PALETTE['accent'] if 18 <= h <= 22 else PALETTE['blue_light']
            for h in hourly['hour']]
ax_hourly.bar(hourly['hour'], hourly['count'], color=bar_hues, width=0.8, zorder=3)
ax_hourly.axvspan(18, 22, alpha=0.08, color=PALETTE['highlight'], zorder=1)
ax_hourly.text(19.5, hourly['count'].max() * 0.92, 'Evening\nPeak',
               fontsize=8, color=PALETTE['highlight'], ha='center', fontweight='bold')
style_axis(ax_hourly,
           title='Hourly Transaction Volume (All Days Combined)',
           xlabel='Hour of Day', ylabel='Transactions')
ax_hourly.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax_hourly.set_xticks(range(0, 24, 2))

for spine in ax_hourly.spines.values():
    spine.set_visible(False)

plt.tight_layout(pad=2.0)
watermark(fig)
plt.savefig('dashboard_4_heatmap.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['light_bg'])
plt.close()
print("  Saved: dashboard_4_heatmap.png")


# ===========================================================================
# DASHBOARD 5 — Regional Payment Preferences
# ===========================================================================
print("Building Dashboard 5 — Regional Payment Preferences...")

# Pivot: regions x methods (successful txns)
regional_pivot = (
    df[df['status'] == 'success']
    .groupby(['region', 'payment_method'])
    .size()
    .unstack('payment_method', fill_value=0)
)
regional_pct = regional_pivot.div(regional_pivot.sum(axis=1), axis=0) * 100
PAYMENT_METHODS_LIST = ['UPI', 'Credit Card', 'Debit Card', 'Net Banking', 'Wallet']
regional_pct = regional_pct[PAYMENT_METHODS_LIST]  # enforce column order

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor(PALETTE['light_bg'])
fig.suptitle('Regional Payment Method Preferences — India',
             fontsize=16, fontweight='bold', color=PALETTE['primary'])

# Stacked horizontal bar
ax_stack = axes[0]
ax_stack.set_facecolor('white')
bar_colors_list = [METHOD_COLORS[m] for m in PAYMENT_METHODS_LIST]
regional_pct_sorted = regional_pct.sort_values('UPI', ascending=True)
left = np.zeros(len(regional_pct_sorted))

for col, color in zip(PAYMENT_METHODS_LIST, bar_colors_list):
    vals = regional_pct_sorted[col].values
    ax_stack.barh(regional_pct_sorted.index, vals, left=left,
                  color=color, height=0.65, label=col)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v > 6:
            ax_stack.text(l + v / 2, i, f'{v:.0f}%',
                          ha='center', va='center',
                          fontsize=7.5, color='white', fontweight='bold')
    left += vals

ax_stack.set_xlim(0, 100)
style_axis(ax_stack, title='Payment Method Share by State (%)',
           xlabel='Share (%)', grid_axis=None)
ax_stack.legend(loc='lower right', fontsize=8, framealpha=0.9)

# Scatter: UPI share vs avg order value by region
ax_scatter = axes[1]
ax_scatter.set_facecolor('white')
region_aov = df[df['status'] == 'success'].groupby('region')['amount'].mean()
upi_share_by_region = regional_pct['UPI']
scatter_df = pd.DataFrame({'upi_share': upi_share_by_region, 'aov': region_aov}).dropna()

scatter = ax_scatter.scatter(
    scatter_df['upi_share'], scatter_df['aov'],
    s=180, c=[PALETTE['accent']], edgecolors=PALETTE['primary'],
    linewidths=1.5, zorder=3, alpha=0.9
)
for region, row in scatter_df.iterrows():
    ax_scatter.annotate(
        region, (row['upi_share'], row['aov']),
        fontsize=7.5, color=PALETTE['primary'],
        xytext=(4, 4), textcoords='offset points'
    )

z2 = np.polyfit(scatter_df['upi_share'], scatter_df['aov'], 1)
p2 = np.poly1d(z2)
xs = np.linspace(scatter_df['upi_share'].min(), scatter_df['upi_share'].max(), 100)
ax_scatter.plot(xs, p2(xs), '--', color=PALETTE['highlight'],
                linewidth=1.5, alpha=0.8, label='Trend')

style_axis(ax_scatter,
           title='UPI Share vs. Average Order Value by State',
           xlabel='UPI Transaction Share (%)',
           ylabel='Avg. Order Value (INR)')
ax_scatter.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'₹{x:,.0f}'))
ax_scatter.legend(fontsize=9)

for ax in axes:
    for spine in ax.spines.values():
        spine.set_visible(False)

plt.tight_layout(pad=2.0)
watermark(fig)
plt.savefig('dashboard_5_regional.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['light_bg'])
plt.close()
print("  Saved: dashboard_5_regional.png")


# ===========================================================================
# Console summary — key insights
# ===========================================================================
print("\n" + "=" * 60)
print("KEY INSIGHTS SUMMARY")
print("=" * 60)

upi_share = (df['payment_method'] == 'UPI').sum() / len(df) * 100
weekend_upi = df[(df['timestamp'].dt.weekday >= 5) & (df['payment_method'] == 'UPI')].shape[0]
weekday_upi = df[(df['timestamp'].dt.weekday <  5) & (df['payment_method'] == 'UPI')].shape[0]
weekend_daily_avg = weekend_upi / (52 * 2)
weekday_daily_avg = weekday_upi / (52 * 5)

print(f"1. UPI dominates at {upi_share:.1f}% of all transactions.")
print(f"2. UPI weekend daily avg ({weekend_daily_avg:.0f}) is "
      f"{weekend_daily_avg/weekday_daily_avg:.1f}x weekday avg ({weekday_daily_avg:.0f}).")
print(f"3. Largest funnel drop: Visit → Cart at "
      f"{funnel.loc[1,'drop_from_prev']:.1f}%.")
print(f"4. Peak hour: {df[df['status']=='success']['hour'].value_counts().idxmax()}:00h.")
upi_success = results['payment_method_summary']
wallet_sr = upi_success.loc[upi_success['payment_method']=='Wallet', 'success_rate_pct'].values[0]
netb_sr   = upi_success.loc[upi_success['payment_method']=='Net Banking', 'success_rate_pct'].values[0]
print(f"5. Wallet success rate ({wallet_sr:.1f}%) outperforms Net Banking ({netb_sr:.1f}%).")
print("=" * 60)
print("\nAll dashboards generated successfully.")

#import json, webbrowser, os

# Export aggregated data to JSON
#export = {
   # "method_summary": results['payment_method_summary'].to_dict(orient='records'),
   # "upi_weekly": upi_weekly[['week','upi_transactions']].to_dict(orient='records'),
   # "funnel": funnel.to_dict(orient='records'),
   # "regional": regional_pct.reset_index().to_dict(orient='records'),
   # "hourly": results['hourly_volume'].to_dict(orient='records'),
#}
#with open('dashboard_data.json', 'w') as f:
   # json.dump(export, f)

 #print("Exported dashboard_data.json")
#webbrowser.open('file://' + os.path.abspath('dashboard.html'))