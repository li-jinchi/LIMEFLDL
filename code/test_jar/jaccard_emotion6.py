import matplotlib.pyplot as plt
from skimage.color import gray2rgb, rgb2gray  # since the code wants color images
from skimage.util import montage  # to make a nice montage of the images
import os
from PIL import Image
import numpy as np
import pandas as pd
import sys
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import PCA
from skimage.color import label2rgb
import random
from LDL_algorithm.algorithm.lrr import LDL_LRR_1

sys.path.append('../GLIME')  # local GLIME modules (lime_image, wrappers, utils)
from LDL_algorithm.algorithm._algorithm_adaptation import AA_KNN
from LDL_algorithm.algorithm._ldl_lrr import LDL_LRR
from LDL_algorithm.algorithm._ldl_scl import LDL_SCL
from LDL_algorithm.algorithm._specialized_algorithms import SA_BFGS
from lime_image import LimeImageExplainer
from wrappers.scikit_image import SegmentationAlgorithm
import scipy.io as sio


def jaccard_coefficient(matrix1, matrix2, threshold=0):
    # 将矩阵转换为二进制形式
    bin_matrix1 = (matrix1 > threshold).astype(int)
    bin_matrix2 = (matrix2 > threshold).astype(int)

    # 计算交集和并集
    intersection = np.sum(bin_matrix1 & bin_matrix2)
    union = np.sum(bin_matrix1 | bin_matrix2)

    # 计算杰卡德系数
    if union == 0:
        return 0.0  # 避免除以零
    return intersection / union


def load_tiff_images(folder_path):
    # 创建一个空列表来存储图像数据
    images = []

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.endswith('.tif') or filename.endswith('.tiff'):  # 确保是TIFF文件
            file_path = os.path.join(folder_path, filename)
            # 使用Pillow打开图像，并将其转换为灰度（如果图像已经是灰度，这一步也可以省略）
            image = Image.open(file_path)
            # 将PIL图像转换为numpy数组
            image_array = np.array(image)
            # 将numpy数组添加到列表中
            images.append(image_array)

            # 使用np.stack将列表中的图像数组堆叠起来
    # 假设所有图像都有相同的尺寸，你可以根据需求选择axis参数（默认是0，堆叠成新的最外层维度）
    stacked_images = np.stack([gray2rgb(iimg) for iimg in images], 0)

    return stacked_images


def load_tiff_images1(folder_path, target_size=(256, 256)):
    # 创建一个空列表来存储图像数据
    images = []

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg')):  # 确保是TIFF文件
            file_path = os.path.join(folder_path, filename)
            # 使用Pillow打开图像，并将其转换为灰度（如果图像已经是灰度，这一步也可以省略）
            image = Image.open(file_path).convert('RGB')
            # 将PIL图像转换为numpy数组

            image = image.resize(target_size)

            image_array = np.array(image)
            # if image.mode != 'RGB':
            #      image_array = gray2rgb(image_array)  # 转换为RGB
            # # 将numpy数组添加到列表中
            images.append(image_array)
    if images:
        try:
            stacked_images = np.stack([img for img in images], axis=0)
            return stacked_images
        except ValueError as e:
            print(f"堆叠图像时出错: {e}")
            print("检查以下图像的形状：")
            for img in images:
                print(img.shape)
            return None
    else:
        return None  # 如果没有加载任何图像，则返回None


# # # 替换为你的TIFF图像文件夹路径
# folder_path = 'jaffed_test//jaffedbase'
# # # 调用函数并打印堆叠后的图像数组的形状
# stacked_images = load_tiff_images(folder_path)
# file_path = 'jaffed_test//newread.xlsx'
model_name = "LIMEFLDL"
dataset = "EMOTION6"
# df = pd.read_excel(file_path)
# df_new = df.iloc[:, 1:-2]
# df = df_new


folder_path = '../GLIME/emotion_6/combined_images'
stacked_images = load_tiff_images1(folder_path)
features_struct = sio.loadmat('../GLIME/emotion_6/emotion6.mat')
y = features_struct['labels']

class PipeStep(object):
    """
    Wrapper for turning functions into pipeline transforms (no-fitting)
    """

    def __init__(self, step_func):
        self._step_func = step_func

    def fit(self, *args):
        return self

    def transform(self, X):
        return self._step_func(X)


# makegray_step = PipeStep(lambda img_list: [rgb2gray(img) for img in img_list])
# flatten_step = PipeStep(lambda img_list: [img.ravel() for img in img_list])
flatten_step = PipeStep(lambda img_list: img_list.reshape(img_list.shape[0], -1))  # 将图像展平
simple_rf_pipeline = Pipeline([
    #('Make Gray', makegray_step),
    ('Flatten Image', flatten_step),
    ('Normalize', Normalizer()),
    ('PCA', PCA(168)),  # 149,168
    ('SCL', LDL_LRR_1(max_iterations=500))
])
X_train, X_test, y_train, y_test = train_test_split(stacked_images, y,  # y,#df.values,
                                                    train_size=0.70, random_state=2024)
simple_rf_pipeline.fit(X_train, y_train)
pipe_pred_test = simple_rf_pipeline.predict(X_test)
kernel_width = 0.25

# 测10轮
s1 = []
for k in range(0, 10):
    random1 = random.randint(0, X_test.shape[0] - 1)
    with open(f"results/{model_name}_{dataset}_consistency_jaccard.txt", "a", encoding="utf-8") as file:
        file.write(f'第{k + 1}轮')
        file.write('\n')
    segmenter = SegmentationAlgorithm('quickshift', kernel_size=4,
                                      max_dist=200, ratio=0.2,
                                      random_seed=2024)
    explainer = LimeImageExplainer(kernel_width=kernel_width, verbose=False, random_state=2024 + k)
    explanation, data = explainer.explain_instance(X_test[random1],
                                                   classifier_fn=simple_rf_pipeline.predict,
                                                   hide_color=None, num_features=20, num_samples=100,
                                                   #distance_metric='l2',
                                                   segmentation_fn=segmenter)
    exp1 = explanation.local_exp

    segmenter = SegmentationAlgorithm('quickshift', kernel_size=4,
                                      max_dist=200, ratio=0.2,
                                      random_seed=2024)
    explainer = LimeImageExplainer(kernel_width=kernel_width, verbose=False, random_state=2000 + k)
    explanation, data= explainer.explain_instance(X_test[random1],
                                                   classifier_fn=simple_rf_pipeline.predict,
                                                   hide_color=None, num_features=20, num_samples=100,
                                                   #distance_metric='l2',
                                                   segmentation_fn=segmenter)
    exp2 = explanation.local_exp
    s = 0
    for i in range(0, 20):
        for j in range(len(exp2)):
            if exp1[i][0] == exp2[j][0]:
                matrix1 = np.array(exp1[i][1])
                matrix2 = np.array(exp2[j][1])
                jaccard_index = jaccard_coefficient(matrix1, matrix2, threshold=0)
                s += jaccard_index
                # print(f"第{exp1[i][0]}个特征的Jaccard Coefficient:", jaccard_index)
                # print(f"第{exp1[i][0]}个特征的index_i")
                # print(f"第{exp1[j][0]}个特征的index_j")
                # print(f"第{exp1[i][0]}个特征的array_i:{exp1[i][1]}")
                # print(f"第{exp1[j][0]}个特征的array_j:{exp2[j][1]}")
                #array_jaccard = np.array2string(jaccard_index)
                # with open("/GLIME/emotion_6/jaffe_consistency_jaccard22.txt", "a", encoding="utf-8") as file:
                #     file.write(f'第{exp1[i][0]}个特征的Jaccard Coefficient:' + array_jaccard)
                #     file.write('\n')
                continue
    ave = s / 20
    ave_array = np.array([ave])
    array_jaccard = np.array2string(ave_array)

    with open(f"results/{model_name}_{dataset}_consistency_jaccard.txt", "a", encoding="utf-8") as file:
        file.write('排名前20个特征的Jaccard Coefficient平均值为:' + array_jaccard)
        file.write('\n')
        file.write('\n')
    s1.append(ave)
m1 = np.mean(s1)
n1 = np.std(s1, ddof=1)
with open(f"results/{model_name}_{dataset}_consistency_jaccard.txt", "a", encoding="utf-8") as file:
    file.write('10轮排名前6个特征的Jaccard Coefficient平均值为:' + array_jaccard)
    file.write(f"{m1} ± {n1}")
    file.write('\n')
    file.write('\n')