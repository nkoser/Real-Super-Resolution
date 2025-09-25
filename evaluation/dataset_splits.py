import numpy as np
import os
import pandas as pd



class DatasetSplits:
    def __init__(self, config):
        self.config = config
        self.root_dir = self.config.root_dir
        self.eval_dir = self.config.eval_dir

    def create_splits(roi_bone_metrics, percent_test, percent_val):
        # Select only the columns relevant to the head and neck region. The indeces might need to be adjusted based on the actual structure of roi_bone_metrics.
        roi_bone_metrics_xct_TbN_head_neck = roi_bone_metrics[:, [0, 20, 24]].copy()
        # Compute the average of the relevant columns
        average_column = np.mean(roi_bone_metrics_xct_TbN_head_neck[:, 1:3], axis=1).reshape(-1, 1)
        # Append the average column to the metrics
        roi_bone_metrics_xct_TbN_head_neck = np.hstack((roi_bone_metrics_xct_TbN_head_neck, average_column))
        # Sort by the average column to ensure a balanced distribution
        roi_bone_metrics_xct_TbN_head_neck = roi_bone_metrics_xct_TbN_head_neck[roi_bone_metrics_xct_TbN_head_neck[:, 3].argsort()]

        # Create splits based on the specified percentages. Start with test set, then validation, and finally training.
        total_samples = roi_bone_metrics_xct_TbN_head_neck.shape[0]
        test_samples = int(total_samples * percent_test)
        val_samples = int(total_samples * percent_val)
        train_samples = total_samples - test_samples - val_samples
        print(f"[Info...] Total samples: {total_samples}, Test samples: {test_samples}, Validation samples: {val_samples}, Train samples: {train_samples}")

        # Generate indices for the splits in a balanced manner. Start with the test set, then validation, and finally training.
        indices = np.arange(total_samples)
        # Sample indices for the test set, then remove them from the remaining indices for validation and training.
        test_indices = np.linspace(indices.min(), indices.max(), test_samples, dtype=int)
        remaining_indices = np.setdiff1d(indices, test_indices)
        # Sample indices for the validation set from the remaining indices.
        val_indices = np.linspace(0, len(remaining_indices)-1, val_samples, dtype=int)
        val_indices = remaining_indices[val_indices]
        # The remaining indices will be used for the training set.
        train_indices = np.setdiff1d(remaining_indices, val_indices)

        # Create a new column to indicate the split type for each sample
        split_column = np.empty(total_samples, dtype=object)
        split_column[test_indices] = "test"
        split_column[val_indices] = "val"
        split_column[train_indices] = "train"
        roi_bone_metrics_xct_TbN_head_neck = np.hstack((roi_bone_metrics_xct_TbN_head_neck, split_column.reshape(-1, 1)))

        # Extract the sample identifiers for each split
        test_list = roi_bone_metrics_xct_TbN_head_neck[roi_bone_metrics_xct_TbN_head_neck[:, 4] == 'test', 0].tolist()
        val_list = roi_bone_metrics_xct_TbN_head_neck[roi_bone_metrics_xct_TbN_head_neck[:, 4] == 'val', 0].tolist()
        train_list = roi_bone_metrics_xct_TbN_head_neck[roi_bone_metrics_xct_TbN_head_neck[:, 4] == 'train', 0].tolist()

        return test_list, val_list, train_list

    def process(self, percent_test, percent_val):
        path_dataset_splits = os.path.join(self.root_dir, "dataset_splits", "dataset_splits.csv")
        if os.path.exists(path_dataset_splits):
            return
        os.makedirs(os.path.dirname(path_dataset_splits), exist_ok=True)
        path_bone_metrics = os.path.join(self.eval_dir, "baseline_hr", "bone_metrics.csv")
        df_bone_metrics = pd.read_csv(path_bone_metrics)

        df_avg = pd.DataFrame({
            "Folder": df_bone_metrics["Folder"],
            "Tb.N_avg_head_neck": df_bone_metrics[["Tb.N_head", "Tb.N_neck"]].mean(axis=1)
        })
        
        df_avg = df_avg.sort_values(by="Tb.N_avg_head_neck").reset_index(drop=True)

        # Create splits based on the specified percentages. Start with test set, then validation, and finally training.
        total_samples = df_avg.shape[0]
        test_samples = int(total_samples * percent_test)
        val_samples = int(total_samples * percent_val)
        train_samples = total_samples - test_samples - val_samples
        print(f"[Info...] Total samples: {total_samples}, Test samples: {test_samples}, Validation samples: {val_samples}, Train samples: {train_samples}")

        # Generate indices for the splits in a balanced manner. Start with the test set, then validation, and finally training.
        indices = np.arange(total_samples)
        # Sample indices for the test set, then remove them from the remaining indices for validation and training.
        test_indices = np.linspace(indices.min(), indices.max(), test_samples, dtype=int)
        remaining_indices = np.setdiff1d(indices, test_indices)
        # Sample indices for the validation set from the remaining indices.
        val_indices = np.linspace(0, len(remaining_indices)-1, val_samples, dtype=int)
        val_indices = remaining_indices[val_indices]
        # The remaining indices will be used for the training set.
        train_indices = np.setdiff1d(remaining_indices, val_indices)

        # Create a new column to indicate the split type for each sample
        df_avg["split"] = "train"
        df_avg.iloc[test_indices, df_avg.columns.get_loc("split")] = "test"
        df_avg.iloc[val_indices, df_avg.columns.get_loc("split")] = "validation"

        df_avg.to_csv(path_dataset_splits, index=False)


if __name__ == "__main__":
    pass
    
    
