import open3d as o3d
import numpy as np
import pandas as pd
import os



class CenterPoints:
    def __init__(self, config):
        self.config = config
        self.label_colors = {int(k): v for k, v in self.config.label_colors._to_dict().items() if k.isdigit()}
        self.label_meanings = {int(k): v for k, v in self.config.label_meanings._to_dict().items() if k.isdigit()}
        self.eval_dir = self.config.eval_dir

    def __select_subpointcloud(self, pcl: o3d.geometry.PointCloud, label: int, label_colors: dict) -> o3d.geometry.PointCloud: #redundant as it is already in BoneRegionMask
        """
        Select subpointcloud from a pointcloud object based on the label encoded in the color attribute.

        Parameters:
            pcl (o3d.geometry.PointCloud): Pointcloud object.
            label (int): Label of the subpointcloud.
            label_colors (dict): Dictionary containing the label colors.
        
        Returns:
            sub_pcl (o3d.geometry.PointCloud): Subpointcloud object for the given label.
        """
        label_color = label_colors[label]
        points = np.asarray(pcl.points)[np.all(np.asarray(pcl.colors) == label_color, axis=1)]
        colors = np.asarray(pcl.colors)[np.all(np.asarray(pcl.colors) == label_color, axis=1)]
        normals = np.asarray(pcl.normals)[np.all(np.asarray(pcl.colors) == label_color, axis=1)]

        sub_pcl = o3d.geometry.PointCloud()
        sub_pcl.points = o3d.utility.Vector3dVector(points)
        sub_pcl.colors = o3d.utility.Vector3dVector(colors)
        sub_pcl.normals = o3d.utility.Vector3dVector(normals)
        return sub_pcl


    def process(self, folder_list: list) -> None:
        output_csv = os.path.join(self.eval_dir, "pointclouds", "roi_coordinates.csv")
        if os.path.exists(output_csv):
            return

        all_rows = []
        for folder in folder_list:
            pcd_path = os.path.join(self.eval_dir, "pointclouds", folder, "labeled_pointcloud.pcd")
            if os.path.exists(pcd_path):
                pcd = o3d.io.read_point_cloud(pcd_path)

                pcl_head = self.__select_subpointcloud(pcd, 2, self.label_colors)
                pcl_neck = self.__select_subpointcloud(pcd, 4, self.label_colors)
                pcl_trochanter = self.__select_subpointcloud(pcd, 1, self.label_colors)
                pcl_shaft = self.__select_subpointcloud(pcd, 3, self.label_colors)

                center_head = pcl_head.get_center()
                center_neck = pcl_neck.get_center()
                center_trochanter = pcl_trochanter.get_center()
                center_shaft = pcl_shaft.get_center()

                all_rows.append([
                    folder,
                    center_head,
                    center_neck,
                    center_trochanter,
                    center_shaft
                ])

        if all_rows:
            df_all = pd.DataFrame(all_rows, columns=["Folder", "Femur Head", "Femur Neck", "Trochanter", "Femur Shaft"])
            df_all.to_csv(output_csv, index=False)
            print(f"Saved center points to {output_csv}")
        else:
            print("No point clouds found to process.")






if __name__ == "__main__":
    pass