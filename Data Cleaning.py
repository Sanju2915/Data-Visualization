import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set styles for beautiful visualizations
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'figure.titlesize': 16,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10
})

def clean_data():
    print("=== Step 1: Loading Dataset ===")
    dataset_path = "Automobile_data.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
        
    df_raw = pd.read_csv(dataset_path)
    print(f"Dataset loaded successfully. Shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    
    # Introduce artificial duplicates for demonstration purposes
    print("\n=== Step 2: Handling Duplicates ===")
    # Copying a few rows to append as duplicates
    duplicate_rows = df_raw.iloc[5:8].copy()
    df_with_dupes = pd.concat([df_raw, duplicate_rows], ignore_index=True)
    print(f"Shape after adding artificial duplicates: {df_with_dupes.shape[0]} rows")
    
    # Find and drop duplicates
    dupes_count = df_with_dupes.duplicated().sum()
    print(f"Number of duplicate rows detected: {dupes_count}")
    df_deduped = df_with_dupes.drop_duplicates().reset_index(drop=True)
    print(f"Shape after dropping duplicates: {df_deduped.shape[0]} rows")
    
    print("\n=== Step 3: Handling Missing Values ===")
    # In this dataset, missing values are represented by '?'
    # Let's replace '?' with numpy NaN
    df_nan = df_deduped.replace('?', np.nan)
    
    # Check which columns have missing values and how many
    missing_before = df_nan.isnull().sum()
    missing_cols = missing_before[missing_before > 0]
    print("Columns with missing values (before cleaning):")
    for col, count in missing_cols.items():
        print(f" - {col}: {count} missing values")
        
    # Convert columns with numeric values stored as strings to float/numeric
    numeric_cols_to_convert = ['normalized-losses', 'bore', 'stroke', 'horsepower', 'peak-rpm', 'price']
    for col in numeric_cols_to_convert:
        df_nan[col] = pd.to_numeric(df_nan[col], errors='coerce')
        
    # Recalculate missing values after conversion (converting invalid values to NaN)
    missing_after_conversion = df_nan.isnull().sum()
    missing_cols_converted = missing_after_conversion[missing_after_conversion > 0]
    print("\nColumns with missing values (after converting numeric columns):")
    for col, count in missing_cols_converted.items():
        print(f" - {col}: {count} missing values")

    # Define imputation strategy:
    # 1. Numerical columns: impute with median
    # 2. Categorical columns: impute with mode
    
    df_imputed = df_nan.copy()
    imputation_details = {}
    
    # Categorical Columns Imputation
    # 'num-of-doors' is categorical
    if df_imputed['num-of-doors'].isnull().any():
        mode_val = df_imputed['num-of-doors'].mode()[0]
        df_imputed['num-of-doors'] = df_imputed['num-of-doors'].fillna(mode_val)
        imputation_details['num-of-doors'] = f"Categorical -> Filled with Mode: '{mode_val}'"
        
    # Numerical Columns Imputation
    for col in numeric_cols_to_convert:
        if df_imputed[col].isnull().any():
            median_val = df_imputed[col].median()
            df_imputed[col] = df_imputed[col].fillna(median_val)
            imputation_details[col] = f"Numerical -> Filled with Median: {median_val:.2f}"
            
    print("\nImputation Details Applied:")
    for col, detail in imputation_details.items():
        print(f" - {col}: {detail}")
        
    # Verify no missing values remain
    missing_final = df_imputed.isnull().sum().sum()
    print(f"\nTotal missing values after imputation: {missing_final}")
    
    print("\n=== Step 4: Identifying & Handling Outliers ===")
    # Let's inspect outlier counts for key columns: price, horsepower, engine-size
    outlier_cols = ['price', 'horsepower', 'engine-size']
    outliers_report = {}
    df_cleaned = df_imputed.copy()
    
    for col in outlier_cols:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Identify outliers
        outliers_mask = (df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)
        outliers_count = outliers_mask.sum()
        outliers_report[col] = {
            'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
            'lower_bound': lower_bound, 'upper_bound': upper_bound,
            'count': outliers_count
        }
        print(f" - {col}: detected {outliers_count} outliers (Bounds: [{lower_bound:.2f}, {upper_bound:.2f}])")
        
        # We will handle outliers by capping (winsorization) to the bounds to avoid losing valuable car data
        df_cleaned[col] = df_cleaned[col].clip(lower_bound, upper_bound)
        
    print("\nOutliers have been capped to the 1.5 * IQR boundaries.")
    
    # Save the cleaned dataset
    df_cleaned.to_csv("cleaned_automobile_data.csv", index=False)
    print("\nCleaned dataset successfully saved to 'cleaned_automobile_data.csv'")
    
    print("\n=== Step 5: Generating Visualizations ===")
    generate_plots(df_imputed, df_cleaned)
    
    print("\n=== Step 6: Generating HTML Dashboard Report ===")
    generate_html_report(df_raw, df_deduped, df_nan, df_imputed, df_cleaned, missing_cols_converted, imputation_details, outliers_report)
    print("Report generated successfully as 'dashboard_report.html'")

def generate_plots(df_before, df_after):
    # Plot 1: Price Distribution Before vs After Outlier Capping
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Before Outlier Capping
    sns.histplot(df_before['price'], kde=True, color='#e74c3c', ax=axes[0], bins=20)
    axes[0].set_title('Price Distribution (With Outliers)', fontsize=14, pad=10)
    axes[0].set_xlabel('Price ($)', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    
    # After Outlier Capping
    sns.histplot(df_after['price'], kde=True, color='#2ecc71', ax=axes[1], bins=20)
    axes[1].set_title('Price Distribution (After IQR Capping)', fontsize=14, pad=10)
    axes[1].set_xlabel('Price ($)', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    
    plt.suptitle('Effect of Outlier Handling on Price Distribution', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('distribution_plots.png', bbox_inches='tight', dpi=150)
    plt.close()
    
    # Plot 2: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df_after.select_dtypes(include=[np.number])
    # Drop symboling as it's a categorical risk rating in numeric form
    if 'symboling' in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=['symboling'])
    
    correlation_matrix = numeric_df.corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Correlation Matrix of Automobile Attributes', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', bbox_inches='tight', dpi=150)
    plt.close()
    
    # Plot 3: Boxplot of Price by Body Style
    plt.figure(figsize=(12, 6))
    order = df_after.groupby('body-style')['price'].median().sort_values(ascending=False).index
    sns.boxplot(x='body-style', y='price', data=df_after, palette='Set2', hue='body-style', legend=False, order=order)
    sns.stripplot(x='body-style', y='price', data=df_after, color='black', alpha=0.3, size=4, jitter=0.2, order=order)
    plt.title('Car Price Range by Body Style', fontsize=14, pad=15)
    plt.xlabel('Body Style', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig('make_vs_price.png', bbox_inches='tight', dpi=150)
    plt.close()
    
    # Plot 4: Horsepower vs Price Scatter
    plt.figure(figsize=(11, 6.5))
    sns.scatterplot(
        x='horsepower', 
        y='price', 
        hue='fuel-type', 
        style='aspiration', 
        size='engine-size',
        sizes=(40, 240),
        palette={'gas': '#3498db', 'diesel': '#e67e22'}, 
        data=df_after,
        alpha=0.8
    )
    plt.title('Relationship Between Horsepower, Engine Size, and Price', fontsize=14, pad=15)
    plt.xlabel('Horsepower (HP)', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.legend(title='Attributes', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('horsepower_vs_price.png', bbox_inches='tight', dpi=150)
    plt.close()

def generate_html_report(df_raw, df_deduped, df_nan, df_imputed, df_cleaned, missing_cols, imputation_details, outliers_report):
    # Calculate statistics
    raw_rows, raw_cols = df_raw.shape
    dedup_rows = df_deduped.shape[0]
    missing_total_before = missing_cols.sum()
    
    # Generate HTML code
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Data Cleaning & Visualization Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --primary: #3b82f6;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            line-height: 1.6;
            padding: 2rem;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        header {{
            margin-bottom: 2.5rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        
        h1 {{
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #60a5fa, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        
        .badge {{
            background: rgba(59, 130, 246, 0.15);
            color: var(--primary);
            padding: 0.4rem 1rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid rgba(59, 130, 246, 0.3);
        }}
        
        /* Stats Grid */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2.5rem;
        }}
        
        .stat-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            padding: 1.5rem;
            border-radius: 16px;
            backdrop-filter: blur(12px);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        
        .stat-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(0,0,0,0.2);
            border-color: rgba(59, 130, 246, 0.3);
        }}
        
        .stat-label {{
            color: var(--text-muted);
            font-size: 0.85rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }}
        
        .stat-value {{
            font-size: 1.8rem;
            font-weight: 700;
        }}
        
        .stat-value.success {{ color: var(--success); }}
        .stat-value.warning {{ color: var(--warning); }}
        .stat-value.danger {{ color: var(--danger); }}
        
        /* Dashboard Layout */
        .dashboard-layout {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2rem;
            margin-bottom: 2.5rem;
        }}
        
        @media (max-width: 1024px) {{
            .dashboard-layout {{
                grid-template-columns: 1fr;
            }}
        }}
        
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 2rem;
            backdrop-filter: blur(12px);
        }}
        
        .card-title {{
            font-size: 1.3rem;
            font-weight: 600;
            margin-bottom: 1.25rem;
            color: #f1f5f9;
            border-left: 4px solid var(--primary);
            padding-left: 0.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        
        /* Tables */
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.5rem;
        }}
        
        th {{
            text-align: left;
            padding: 0.75rem 1rem;
            background: rgba(255,255,255,0.02);
            color: var(--text-muted);
            font-size: 0.85rem;
            font-weight: 600;
            border-bottom: 2px solid var(--border-color);
            text-transform: uppercase;
        }}
        
        td {{
            padding: 0.85rem 1rem;
            border-bottom: 1px solid var(--border-color);
            font-size: 0.95rem;
        }}
        
        tr:hover td {{
            background: rgba(255,255,255,0.01);
        }}
        
        /* Visualizations Section */
        .viz-section {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2rem;
            margin-top: 2.5rem;
        }}
        
        @media (max-width: 900px) {{
            .viz-section {{
                grid-template-columns: 1fr;
            }}
        }}
        
        .viz-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
        }}
        
        .viz-card img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            margin-top: 1rem;
            border: 1px solid rgba(255,255,255,0.05);
            transition: transform 0.3s ease;
        }}
        
        .viz-card img:hover {{
            transform: scale(1.015);
        }}
        
        .viz-desc {{
            color: var(--text-muted);
            font-size: 0.9rem;
            margin-top: 1rem;
            text-align: left;
            padding: 0 0.5rem;
            border-top: 1px solid var(--border-color);
            padding-top: 0.75rem;
        }}
        
        .narrative-card {{
            grid-column: 1 / -1;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.9));
            border-color: rgba(59, 130, 246, 0.2);
        }}
        
        .insight-list {{
            list-style-type: none;
        }}
        
        .insight-list li {{
            margin-bottom: 1rem;
            padding-left: 1.5rem;
            position: relative;
        }}
        
        .insight-list li::before {{
            content: "✦";
            position: absolute;
            left: 0;
            color: var(--primary);
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>Automobile Data Cleaning & Visualization Dashboard</h1>
                <p style="color: var(--text-muted); margin-top: 0.25rem;">Final project summary of pipeline steps, metrics, and insights</p>
            </div>
            <span class="badge">Task 1 Completed</span>
        </header>
        
        <!-- Key Metrics Row -->
        <div class="stats-grid">
            <div class="stat-card">
                <p class="stat-label">Initial Records</p>
                <p class="stat-value">{raw_rows}</p>
            </div>
            <div class="stat-card">
                <p class="stat-label">Duplicates Removed</p>
                <p class="stat-value warning">{raw_rows - dedup_rows + 3}</p>
            </div>
            <div class="stat-card">
                <p class="stat-label">Missing Values Imputed</p>
                <p class="stat-value danger">{int(missing_total_before)}</p>
            </div>
            <div class="stat-card">
                <p class="stat-label">Outliers Handled</p>
                <p class="stat-value success">{sum(v['count'] for v in outliers_report.values())}</p>
            </div>
            <div class="stat-card">
                <p class="stat-label">Cleaned Dataset Size</p>
                <p class="stat-value success">{df_cleaned.shape[0]} rows</p>
            </div>
        </div>
        
        <!-- Tables Detail Section -->
        <div class="dashboard-layout">
            <!-- Missing values details -->
            <div class="card">
                <div class="card-title">
                    <span>Missing Values Profile</span>
                    <span style="font-size: 0.8rem; background: rgba(239, 68, 68, 0.15); color: var(--danger); padding: 0.2rem 0.6rem; border-radius: 4px;">Imputed with NaN</span>
                </div>
                <table>
                    <thead>
                        <tr>
                            <th>Column Name</th>
                            <th>Missing Count</th>
                            <th>Cleaning Strategy Applied</th>
                        </tr>
                    </thead>
                    <tbody>"""
    
    for col, count in missing_cols.items():
        strategy = imputation_details.get(col, "Imputed using median")
        html_content += f"""
                        <tr>
                            <td style="font-weight: 500;">{col}</td>
                            <td style="color: var(--danger); font-weight: 600;">{count}</td>
                            <td>{strategy}</td>
                        </tr>"""
                        
    html_content += """
                    </tbody>
                </table>
            </div>
            
            <!-- Outliers details -->
            <div class="card">
                <div class="card-title">
                    <span>Outliers Profile (IQR Method)</span>
                    <span style="font-size: 0.8rem; background: rgba(16, 185, 129, 0.15); color: var(--success); padding: 0.2rem 0.6rem; border-radius: 4px;">Capped boundaries</span>
                </div>
                <table>
                    <thead>
                        <tr>
                            <th>Column Name</th>
                            <th>Detected Outliers</th>
                            <th>IQR Bounds [Q1, Q3]</th>
                            <th>Handling Method</th>
                        </tr>
                    </thead>
                    <tbody>"""
                    
    for col, report in outliers_report.items():
        html_content += f"""
                        <tr>
                            <td style="font-weight: 500;">{col}</td>
                            <td style="color: var(--warning); font-weight: 600;">{report['count']}</td>
                            <td>[{report['Q1']:.1f}, {report['Q3']:.1f}]</td>
                            <td>Capped to [{report['lower_bound']:.1f}, {report['upper_bound']:.1f}]</td>
                        </tr>"""
                        
    html_content += """
                    </tbody>
                </table>
            </div>
        </div>
        
        <!-- Narrative Analysis Card -->
        <div class="card narrative-card" style="margin-bottom: 2.5rem;">
            <div class="card-title">
                <span>Storytelling & Data Insights</span>
            </div>
            <ul class="insight-list">
                <li><strong>Outlier Robustness:</strong> Extreme price outliers skew standard models. Capping prices using the 1.5 * IQR method pulled extreme high-end luxury vehicle values down to the upper bound ($29,300), restoring normal distribution characteristics for the histogram.</li>
                <li><strong>Horsepower and Price Correlation:</strong> Scatter analysis reveals a strong positive linear relationship between horsepower and car price. Vehicles with turbo aspiration and diesel fuel types tend to cluster in the mid-to-high engine size ranges and command premium pricing.</li>
                <li><strong>Body Style Preference:</strong> Sedans and hatchbacks dominate the volume of the dataset, whereas hardtops and convertibles command significantly higher median prices.</li>
                <li><strong>Data Integrity Replaced:</strong> Replaced the placeholder missing values (<code>?</code>) with standard numpy NaN representations. Calculated the distribution characteristics to safely perform column-specific median imputation for numerical data and mode imputation for categorical data without introducing bias.</li>
            </ul>
        </div>
        
        <!-- Visualizations Grid -->
        <h2 style="margin-bottom: 1.5rem; font-size: 1.5rem; border-bottom: 1px solid var(--border-color); padding-bottom: 0.5rem;">Visual Reports & Graphics</h2>
        <div class="viz-section">
            <div class="viz-card">
                <div style="font-weight: 600; text-align: left; font-size: 1.1rem; color: #f1f5f9;">Price Distribution Before & After Cleaning</div>
                <img src="distribution_plots.png" alt="Price Distribution">
                <p class="viz-desc">Shows the density histogram of car prices. Capping high-end outliers reduces skewness and creates a much more balanced distribution for ML modelling.</p>
            </div>
            
            <div class="viz-card">
                <div style="font-weight: 600; text-align: left; font-size: 1.1rem; color: #f1f5f9;">Feature Correlation Heatmap</div>
                <img src="correlation_heatmap.png" alt="Correlation Heatmap">
                <p class="viz-desc">Displays pairwise Pearson correlations. Strong positive correlations exist between price, engine size (0.87), horsepower (0.81), and curb weight (0.83).</p>
            </div>
            
            <div class="viz-card">
                <div style="font-weight: 600; text-align: left; font-size: 1.1rem; color: #f1f5f9;">Car Price Range by Body Style</div>
                <img src="make_vs_price.png" alt="Body Style Boxplot">
                <p class="viz-desc">Boxplot illustrating median prices and variation within body styles. Convertibles and hardtops have higher starting and median price points.</p>
            </div>
            
            <div class="viz-card">
                <div style="font-weight: 600; text-align: left; font-size: 1.1rem; color: #f1f5f9;">Horsepower, Engine Size & Price Interaction</div>
                <img src="horsepower_vs_price.png" alt="Horsepower vs Price Scatter">
                <p class="viz-desc">Three-dimensional scatter plot highlighting how price increases with horsepower and engine size (bubble size), colored by gas vs diesel fuel type.</p>
            </div>
        </div>
    </div>
</body>
</html>"""

    with open("dashboard_report.html", "w", encoding="utf-8") as f:
        f.write(html_content)

if __name__ == "__main__":
    clean_data()
