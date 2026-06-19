# ============================================================
# TITANIC EDA PROJECT
# Author: Pranesh
# Goal: Analyze Titanic passenger data to find survival patterns
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')   # suppress unnecessary warnings

# ── Visual Style ─────────────────────────────────────────────
sns.set_theme(style='whitegrid')    # clean white background
plt.rcParams['figure.dpi'] = 100    # chart resolution
plt.rcParams['font.size'] = 11      # default font size

# ── Load Data ────────────────────────────────────────────────
df = sns.load_dataset('titanic')

print("=" * 50)
print("TITANIC DATASET LOADED")
print("=" * 50)
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print(f"\nColumn Names:\n{list(df.columns)}")

print("\n" + "=" * 50)
print("STEP 1: UNDERSTANDING THE DATA")
print("=" * 50)

# First look
print("\n── First 5 rows ──")
print(df.head())

# Data types and null counts
print("\n── Data Info ──")
print(df.info())

# Statistical summary
print("\n── Statistical Summary ──")
print(df.describe().round(2))

print("\n" + "=" * 50)
print("STEP 2: DATA QUALITY CHECK")
print("=" * 50)

# ── Missing Values ────────────────────────────────────────────
print("\n── Missing Values ──")
missing = pd.DataFrame({
    'Missing Count': df.isnull().sum(),
    'Missing %'    : (df.isnull().sum() / len(df) * 100).round(2)
})
missing = missing[missing['Missing Count'] > 0].sort_values(
    'Missing %', ascending=False
)
print(missing)

# ── Duplicate Rows ────────────────────────────────────────────
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ── Unique Values in Categorical Columns ──────────────────────
cat_cols = ['sex', 'embarked', 'class', 'who', 'alive']
print("\n── Unique Values in Categorical Columns ──")
for col in cat_cols:
    print(f"{col:12} → {df[col].unique()}")

print("\n" + "=" * 50)
print("STEP 3: DATA CLEANING")
print("=" * 50)

# ── Fill Missing Values ───────────────────────────────────────
# Age: fill with median (better than mean for skewed data)
df['age'] = df['age'].fillna(df['age'].median())
print(f"Age nulls after fill  : {df['age'].isnull().sum()}")

# Embarked: fill with mode (most frequent port)
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
print(f"Embarked nulls after  : {df['embarked'].isnull().sum()}")

# ── Drop Columns ──────────────────────────────────────────────
# deck: 77% missing — not useful
# embark_town: duplicate of embarked
# alive: duplicate of survived (text version)
# who: similar to sex + age combined

cols_to_drop = ['deck', 'embark_town', 'alive', 'who']
df = df.drop(columns=cols_to_drop)
print(f"\nColumns after dropping : {list(df.columns)}")

# ── Create New Features ───────────────────────────────────────
# Family size — total family members on board
df['family_size'] = df['sibsp'] + df['parch'] + 1
print(f"\nFamily size range: {df['family_size'].min()} to {df['family_size'].max()}")

# Is alone — passenger travelling solo?
df['is_alone'] = (df['family_size'] == 1).astype(int)
print(f"Alone passengers: {df['is_alone'].sum()} out of {len(df)}")

# Age group — categorize ages
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
)
print(f"\nAge group distribution:\n{df['age_group'].value_counts()}")

print(f"\nFinal dataset shape: {df.shape}")
print("Data cleaning complete ✓")

print("\n" + "=" * 50)
print("STEP 4: EXPLORATORY ANALYSIS")
print("=" * 50)

# ── Q1: Overall Survival Rate ─────────────────────────────────
"""survival_counts = df['survived'].value_counts()
survival_rate   = df['survived'].mean() * 100

print(f"\nOverall Survival Rate: {survival_rate:.1f}%")
print(f"Survived    : {survival_counts[1]}")
print(f"Did not     : {survival_counts[0]}")

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ['Did Not Survive', 'Survived'],
    survival_counts.values,
    color=['#e74c3c', '#2ecc71'],
    edgecolor='black',
    width=0.5
)

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            height + 3, str(int(height)),
            ha='center', fontsize=13, fontweight='bold')

ax.set_title(f'Overall Survival — {survival_rate:.1f}% Survived',
             fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Passengers')
ax.set_ylim(0, 600)
plt.tight_layout()
plt.savefig('charts/01_overall_survival.png', dpi=150)
plt.show()
print("Chart 1 saved ✓")"""

# ── Q2: Survival by Passenger Class ──────────────────────────
"""class_survival = df.groupby('pclass')['survived'].agg(
    ['sum','count','mean']
).round(3)
class_survival.columns = ['Survived','Total','Rate']
class_survival['Rate'] = (class_survival['Rate'] * 100).round(1)
print(f"\nSurvival by Class:\n{class_survival}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Survival by Passenger Class', fontsize=15, fontweight='bold')

# Left: count
sns.countplot(data=df, x='pclass', hue='survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0])
axes[0].set_title('Count of Survivors per Class')
axes[0].set_xlabel('Passenger Class')
axes[0].legend(['Did Not Survive','Survived'])

# Right: survival rate
rates = df.groupby('pclass')['survived'].mean() * 100
axes[1].bar(['1st Class','2nd Class','3rd Class'],
            rates.values,
            color=['#2ecc71','#f39c12','#e74c3c'],
            edgecolor='black')
for i, v in enumerate(rates.values):
    axes[1].text(i, v + 1, f'{v:.1f}%',
                 ha='center', fontweight='bold')
axes[1].set_title('Survival Rate per Class (%)')
axes[1].set_ylabel('Survival Rate (%)')
axes[1].set_ylim(0, 80)

plt.tight_layout()
plt.savefig('charts/02_survival_by_class.png', dpi=150)
plt.show()
print("Chart 2 saved ✓")"""

# ── Q3: Survival by Gender ────────────────────────────────────
"""gender_survival = df.groupby('sex')['survived'].mean() * 100
print(f"\nSurvival Rate by Gender:\n{gender_survival.round(1)}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Survival by Gender', fontsize=15, fontweight='bold')

# Left: count chart
sns.countplot(data=df, x='sex', hue='survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0])
axes[0].set_title('Survival Count by Gender')
axes[0].set_xlabel('Gender')
axes[0].legend(['Did Not Survive','Survived'])

# Right: rate chart
colors = ['#e74c3c' if x < 50 else '#2ecc71'
          for x in gender_survival.values]
bars = axes[1].bar(gender_survival.index,
                   gender_survival.values,
                   color=colors, edgecolor='black')
for bar, val in zip(bars, gender_survival.values):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 val + 1, f'{val:.1f}%',
                 ha='center', fontweight='bold')
axes[1].set_title('Survival Rate by Gender (%)')
axes[1].set_ylabel('Survival Rate (%)')
axes[1].set_ylim(0, 85)

plt.tight_layout()
plt.savefig('charts/03_survival_by_gender.png', dpi=150)
plt.show()
print("Chart 3 saved ✓")"""

# ── Q4: Age Distribution & Survival ──────────────────────────
"""print(f"\nAge Statistics:")
print(f"Mean age    : {df['age'].mean():.1f}")
print(f"Median age  : {df['age'].median():.1f}")
print(f"Youngest    : {df['age'].min():.1f}")
print(f"Oldest      : {df['age'].max():.1f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Age Analysis', fontsize=15, fontweight='bold')

# Left: age distribution by survival
axes[0].hist(df[df['survived']==0]['age'], bins=25,
             alpha=0.7, color='#e74c3c',
             label='Did Not Survive', edgecolor='black')
axes[0].hist(df[df['survived']==1]['age'], bins=25,
             alpha=0.7, color='#2ecc71',
             label='Survived', edgecolor='black')
axes[0].set_title('Age Distribution by Survival')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Count')
axes[0].legend()

# Right: survival rate by age group
age_survival = df.groupby('age_group', observed=True)['survived'].mean() * 100
bars = axes[1].bar(age_survival.index,
                   age_survival.values,
                   color=['#3498db','#9b59b6','#f39c12',
                          '#e74c3c','#95a5a6'],
                   edgecolor='black')
for bar, val in zip(bars, age_survival.values):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 val + 1, f'{val:.1f}%',
                 ha='center', fontweight='bold', fontsize=10)
axes[1].set_title('Survival Rate by Age Group (%)')
axes[1].set_ylabel('Survival Rate (%)')
axes[1].set_ylim(0, 65)

plt.tight_layout()
plt.savefig('charts/04_age_analysis.png', dpi=150)
plt.show()
print("Chart 4 saved ✓")"""

# ── Q5: Fare Analysis ─────────────────────────────────────────
"""print(f"\nFare Statistics:")
print(f"Mean fare   : £{df['fare'].mean():.2f}")
print(f"Median fare : £{df['fare'].median():.2f}")
print(f"Max fare    : £{df['fare'].max():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Fare Analysis', fontsize=15, fontweight='bold')

# Left: fare histogram
axes[0].hist(df['fare'], bins=40,
             color='steelblue', edgecolor='black', alpha=0.8)
axes[0].axvline(df['fare'].median(), color='red',
                linestyle='--', linewidth=2,
                label=f"Median: £{df['fare'].median():.1f}")
axes[0].axvline(df['fare'].mean(), color='orange',
                linestyle='--', linewidth=2,
                label=f"Mean: £{df['fare'].mean():.1f}")
axes[0].set_title('Fare Distribution (Right Skewed)')
axes[0].set_xlabel('Fare (£)')
axes[0].set_ylabel('Count')
axes[0].set_xlim(0, 300)
axes[0].legend()

# Right: fare boxplot by class
sns.boxplot(data=df, x='pclass', y='fare',
            palette='Set2', ax=axes[1])
axes[1].set_title('Fare by Passenger Class')
axes[1].set_xlabel('Passenger Class')
axes[1].set_ylabel('Fare (£)')
axes[1].set_ylim(0, 300)

plt.tight_layout()
plt.savefig('charts/05_fare_analysis.png', dpi=150)
plt.show()
print("Chart 5 saved ✓")"""

# ── Q6: Correlation Heatmap ───────────────────────────────────
"""num_cols = ['survived','pclass','age','sibsp',
            'parch','fare','family_size','is_alone']
corr = df[num_cols].corr()

print("\nCorrelation with Survived:")
print(corr['survived'].sort_values(ascending=False).round(3))

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    corr,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    square=True,
    linewidths=0.5,
    ax=ax
)

ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/06_correlation_heatmap.png', dpi=150)
plt.show()
print("Chart 6 saved ✓")"""

# ── Q7: Full Dashboard ────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('TITANIC COMPLETE EDA DASHBOARD',
             fontsize=18, fontweight='bold', y=1.01)

# 1. Overall survival
sns.countplot(data=df, x='survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0,0])
axes[0,0].set_title('1. Overall Survival')
axes[0,0].set_xticklabels(['Died','Survived'])
axes[0,0].set_xlabel('')

# 2. Survival by class
sns.countplot(data=df, x='pclass', hue='survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0,1])
axes[0,1].set_title('2. Survival by Class')
axes[0,1].legend(['Died','Survived'], fontsize=9)
axes[0,1].set_xlabel('Passenger Class')

# 3. Survival by gender
sns.countplot(data=df, x='sex', hue='survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0,2])
axes[0,2].set_title('3. Survival by Gender')
axes[0,2].legend(['Died','Survived'], fontsize=9)
axes[0,2].set_xlabel('Gender')

# 4. Age distribution
axes[1,0].hist(df[df['survived']==0]['age'],
               bins=25, alpha=0.7, color='#e74c3c',
               label='Died', edgecolor='black')
axes[1,0].hist(df[df['survived']==1]['age'],
               bins=25, alpha=0.7, color='#2ecc71',
               label='Survived', edgecolor='black')
axes[1,0].set_title('4. Age Distribution by Survival')
axes[1,0].set_xlabel('Age')
axes[1,0].legend()

# 5. Fare boxplot by class
sns.boxplot(data=df, x='pclass', y='fare',
            palette='Set2', ax=axes[1,1])
axes[1,1].set_title('5. Fare by Passenger Class')
axes[1,1].set_ylim(0, 280)
axes[1,1].set_xlabel('Passenger Class')

# 6. Family size vs survival
family_surv = df.groupby('family_size')['survived'].mean() * 100
axes[1,2].bar(family_surv.index, family_surv.values,
              color='steelblue', edgecolor='black')
axes[1,2].set_title('6. Survival Rate by Family Size')
axes[1,2].set_xlabel('Family Size')
axes[1,2].set_ylabel('Survival Rate (%)')

plt.tight_layout()
plt.savefig('charts/07_full_dashboard.png', dpi=150,
            bbox_inches='tight')
plt.show()
print("Dashboard saved ✓")


print("\n" + "=" * 55)
print("FINAL EDA INSIGHTS SUMMARY")
print("=" * 55)

insights = [
    "1. Only 38.4% of passengers survived overall",
    "2. 1st class: 63% survived | 3rd class: only 24%",
    "3. Females: 74% survived | Males: only 19% survived",
    "4. Children had the highest survival rate: ~58%",
    "5. Fare is right-skewed — log transformation needed",
    "6. pclass is most negatively correlated with survival",
    "7. Solo travelers had lower survival than small families",
    "8. 77% of deck info is missing — dropped that column",
    "9. Median age is 28 years — young adult passengers",
    "10. Best features for ML: sex, pclass, age, fare"
]

for insight in insights:
    print(f"  ✓ {insight}")

print("\n" + "=" * 55)
print("RECOMMENDED FEATURES FOR ML MODEL")
print("=" * 55)
print("  → sex (most important)")
print("  → pclass")
print("  → age (after filling nulls with median)")
print("  → fare (after log transformation)")
print("  → family_size (engineered feature)")
print("  → is_alone (engineered feature)")
print("  → embarked")
print("\nFeatures to DROP:")
print("  → deck (77% missing)")
print("  → name, ticket (not useful as raw text)")
print("\nEDA Complete! Charts saved in charts/ folder ✓")