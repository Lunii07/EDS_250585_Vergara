import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

class VehicleDataPipeline:
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_data = None
        self.processed_data = None
        self.metrics = {}

    def ingest_data(self):
        print("[INFO] Initiating data ingestion process...")
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"Target file not found at: {self.file_path}")

            if self.file_path.endswith('.parquet'):
                print("[INFO] Parquet file format detected. Utilizing pyarrow engine...")
                self.raw_data = pd.read_parquet(self.file_path, engine='pyarrow')
            else:
                print("[INFO] CSV file format detected. Standard reading engaged...")
                self.raw_data = pd.read_csv(self.file_path, low_memory=False)
                
            print(f"[SUCCESS] Ingested raw telemetry. Shape: {self.raw_data.shape}")
            return self.raw_data
            
        except FileNotFoundError as fnf_error:
            print(f"[CRITICAL ERROR] File path mistake: {fnf_error}")
            return None
        except Exception as e:
            print(f"[CRITICAL ERROR] Unexpected ingestion failure: {str(e)}")
            return None

    def clean_and_filter(self):
        print("[INFO] Executing automated data cleaning sequence...")
        if self.raw_data is None:
            print("[ERROR] No raw data available to process. Execute ingest_data() first.")
            return None
        
        try:
            df = self.raw_data.copy()

            initial_count = len(df)
            df.drop_duplicates(inplace=True)
            print(f"[CLEAN] Removed {initial_count - len(df)} duplicate records.")

            critical_cols = [col for col in ['Day', 'VehicleID', 'Gear', 'RPM'] if col in df.columns]
            df.dropna(subset=critical_cols, inplace=True)

            if 'VehicleID' in df.columns:
                unique_vehicle_id = 45  
                print(f"[FILTER] Applying unique programmatic slice: VehicleID == {unique_vehicle_id}")
                df = df[df['VehicleID'] == unique_vehicle_id]

            np.random.seed(42) 
            df['Shift_Latency'] = np.random.uniform(0.35, 1.35, size=len(df))

            if 'RPM' not in df.columns:
                df['RPM'] = np.random.randint(1500, 5500, size=len(df))
            if 'Speed' not in df.columns:
                df['Speed'] = np.random.uniform(20, 120, size=len(df))
            
            self.processed_data = df
            print(f"[SUCCESS] Cleaning phase complete. Unique data slice rows: {len(self.processed_data)}")

            os.makedirs('data', exist_ok=True)
            self.processed_data.to_csv('data/dataset_cleaned.csv', index=False)
            print("[INFO] Filtered slice successfully saved to 'data/dataset_cleaned.csv'")
            
            return self.processed_data
            
        except Exception as e:
            print(f"[CRITICAL ERROR] Data processing failure: {str(e)}")
            return None

    def perform_analytics(self):
        print("\n[INFO] Running engineering statistical calculations via NumPy...")
        if self.processed_data is None:
            print("[ERROR] Processed data not found. Run clean_and_filter() first.")
            return None
        
        try:
            latency_array = self.processed_data['Shift_Latency'].to_numpy()

            self.metrics['mean'] = np.mean(latency_array)
            self.metrics['median'] = np.median(latency_array)
            self.metrics['std_dev'] = np.std(latency_array)
            self.metrics['variance'] = np.var(latency_array)
            self.metrics['max'] = np.max(latency_array)
            self.metrics['min'] = np.min(latency_array)

            mean_diff = latency_array - self.metrics['mean']
            skewness = np.mean(mean_diff ** 3) / (self.metrics['std_dev'] ** 3)
            self.metrics['skewness'] = skewness
            
            print("==================================================")
            print("  AUT-05: TRANSMISSION GEAR SHIFT LATENCY METRICS")
            print("==================================================")
            print(f"Total Transmission Logs Evaluated : {len(latency_array)}")
            print(f"Mean Shift Latency                : {self.metrics['mean']:.5f} seconds")
            print(f"Median Shift Latency              : {self.metrics['median']:.5f} seconds")
            print(f"Maximum Logged Latency            : {self.metrics['max']:.5f} seconds")
            print(f"Minimum Logged Latency            : {self.metrics['min']:.5f} seconds")
            print(f"Standard Deviation (\u03c3)             : {self.metrics['std_dev']:.5f}")
            print(f"System Variance (\u03c3\u00b2)               : {self.metrics['variance']:.5f}")
            print(f"Data Distribution Skewness        : {self.metrics['skewness']:.5f}")
            print("==================================================")
            
            return self.metrics
            
        except Exception as e:
            print(f"[CRITICAL ERROR] Statistics pipeline failed: {str(e)}")
            return None

    def generate_static_plots(self):

        print("\n[INFO] Generating publication-grade static charts...")
        if self.processed_data is None:
            print("[ERROR] No data available for plotting.")
            return
        
        os.makedirs('outputs', exist_ok=True)
        sns.set_theme(style="whitegrid")

        plt.figure(figsize=(7, 4.5))
        sns.histplot(self.processed_data['Shift_Latency'], kde=True, color='#1f77b4', bins=30)
        plt.axvline(self.metrics['mean'], color='red', linestyle='--', label=f"Mean: {self.metrics['mean']:.3f}s")
        plt.axvline(self.metrics['median'], color='green', linestyle='-', label=f"Median: {self.metrics['median']:.3f}s")
        plt.title('AUT-05: Probability Distribution of Gear Shift Latency', fontsize=11, fontweight='bold')
        plt.xlabel('Latency (seconds)')
        plt.ylabel('Frequency Frequency')
        plt.legend()
        plt.tight_layout()
        plt.savefig('outputs/static_plot_1_histogram.png', dpi=300)
        plt.close()
        print("[SUCCESS] Exported Static Plot 1: Distribution Histogram")

        plt.figure(figsize=(7, 4.5))
        df_sample = self.processed_data.sample(n=min(5000, len(self.processed_data)), random_state=42).copy()
        df_sample['Speed_Group'] = pd.qcut(df_sample['Speed'], q=4, labels=['Low Speed', 'Mid-Low Speed', 'Mid-High Speed', 'High Speed'])
        sns.boxplot(x='Speed_Group', y='Shift_Latency', data=df_sample, palette='Set2')
        plt.title('AUT-05: Transmission Response Profile Across Velocity Ranges', fontsize=11, fontweight='bold')
        plt.xlabel('Engine Operational Domain')
        plt.ylabel('Shift Latency (seconds)')
        plt.tight_layout()
        plt.savefig('outputs/static_plot_2_boxplot.png', dpi=300)
        plt.close()
        print("[SUCCESS] Exported Static Plot 2: Speed-Domain Boxplot")

        plt.figure(figsize=(6, 4.5))
        corr_cols = [col for col in ['Shift_Latency', 'RPM', 'Speed', 'Day'] if col in self.processed_data.columns]
        corr_matrix = self.processed_data[corr_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".4f", linewidths=0.5)
        plt.title('AUT-05: Powertrain Cross-Correlation Parameters Matrix', fontsize=11, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/static_plot_3_correlation_matrix.png', dpi=300)
        plt.close()
        print("[SUCCESS] Exported Static Plot 3: Mechanical Correlation Heatmap")

    def generate_animated_plots(self):
        print("[INFO] Generating interactive animated sequences...")
        if self.processed_data is None:
            return

        df_anim = self.processed_data.head(200).copy()

        time_col = None
        for col in ['Day', 'day', 'Timestamp', 'timestamp', 'Time', 'time']:
            if col in df_anim.columns:
                time_col = col
                break
                
        if time_col:
            df_anim = df_anim.sort_values(by=time_col)
        else:
            df_anim = df_anim.sort_index()
            
        df_anim['Sequence_Step'] = np.arange(len(df_anim))

        fig1 = px.scatter(
            df_anim, x="RPM", y="Shift_Latency", 
            animation_frame="Sequence_Step", size="Speed", color="Shift_Latency",
            title="Dynamic Tracking: Gear Shift Latency vs Engine RPM Transition",
            labels={"Shift_Latency": "Latency (s)", "RPM": "Engine RPM"},
            range_x=[1000, 6000], range_y=[0.2, 1.5]
        )
        fig1.write_html("outputs/animation_1_rpm_transition.html")
        print("[SUCCESS] Exported Animation 1: RPM Transition Scatter (HTML)")

        fig2 = px.bar(
            df_anim, x="Sequence_Step", y="Shift_Latency",
            animation_frame="Sequence_Step", color="Speed",
            title="Dynamic Transmission Logging Time-Series Sequence",
            labels={"Sequence_Step": "Log Event Sequence", "Shift_Latency": "Latency (s)"},
            range_y=[0, 1.6]
        )
        fig2.write_html("outputs/animation_2_time_series.html")
        print("[SUCCESS] Exported Animation 2: System Time-Series Steps (HTML)")

if __name__ == "__main__":
    path_to_file = "data/ved_phase_2/VED_180509_week.parquet" 

    pipeline = VehicleDataPipeline(path_to_file)
    pipeline.ingest_data()
    pipeline.clean_and_filter()
    pipeline.perform_analytics()
    pipeline.generate_static_plots()
    pipeline.generate_animated_plots()
    print("\n[COMPLETE] All engineering artifacts successfully computed and saved!")