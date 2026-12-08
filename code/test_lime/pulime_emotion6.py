from matplotlib import pyplot as plt
from skimage.color import gray2rgb, rgb2gray, label2rgb  # since the code wants color images
import os
import sys
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import PCA

from LDL_algorithm.algorithm._algorithm_adaptation import AA_KNN
from LDL_algorithm.algorithm._ldl_lrr import LDL_LRR
from LDL_algorithm.algorithm._ldl_scl import LDL_SCL
from LDL_algorithm.algorithm._specialized_algorithms import SA_BFGS
from lime.lime_image import LimeImageExplainer
from lime.wrappers.scikit_image import SegmentationAlgorithm
from LDL_algorithm import metrics
import scipy.io as sio

from LDL_algorithm.algorithm.lrr import LDL_LRR_1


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
def load_tiff_images1(folder_path,target_size=(256, 256)):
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
def apply_mask(image, mask, color=(255, 0, 0), alpha=0.4):
    """在 RGB 图像上叠加半透明的掩码"""
    masked_image = image.copy()
    for c in range(3):  # 对 RGB 的每个通道进行处理
        masked_image[:, :, c] = np.where(mask == 0,
                                         masked_image[:, :, c],
                                         masked_image[:, :, c] * (1 - alpha) + color[c] * alpha)
    return masked_image
if __name__=="__main__":
    #folder_path = 'C://Users//Lenovo//Desktop//LDL_interpreter-main//GLIME//fgnet_test//images'
    #folder_path = 'C://Users//Lenovo//Desktop//LDL_interpreter-main//GLIME//jaffed_test//jaffedbase'
    folder_path = '../GLIME/emotion_6/combined_images'
    stacked_images = load_tiff_images1(folder_path)
    features_struct = sio.loadmat('../GLIME/emotion_6/emotion6.mat')
    y = features_struct['labels']
    # new_y = np.vstack((y[14], y[np.arange(y.shape[0]) != 14]))
    # file_path = 'C://Users//Lenovo\Desktop//LDL_interpreter-main//GLIME//jaffed_test//newread.xlsx'
    # df = pd.read_excel(file_path)
    # df_new = df.iloc[:, 1:-2]
    # df = df_new

    #makegray_step = PipeStep(lambda img_list: [rgb2gray(img) for img in img_list])
    flatten_step = PipeStep(lambda img_list: img_list.reshape(img_list.shape[0], -1))  # 将图像展平
    #flatten_step = PipeStep(lambda img_list: [img.ravel() for img in img_list])

    simple_rf_pipeline = Pipeline([
        #('Make Gray', makegray_step),
        ('Flatten Image', flatten_step),
        ('Normalize', Normalizer()),
        ('PCA', PCA(168)),
        ('LRR', LDL_LRR_1(max_iterations=500))
    ])
    X_train, X_test, y_train, y_test = train_test_split(stacked_images, y,#df.values,#y,#new_y ,df.values,
                                                        train_size=0.70, random_state=2024)
    simple_rf_pipeline.fit(X_train, y_train)

    pipe_pred_test = simple_rf_pipeline.predict(X_test)

    #print("pipe_pred_test",metrics.kl_divergence(y_test,pipe_pred_test))
    # loaded_all_Q = np.load('jaffe_image_exp.npy', allow_pickle=True)

    kernel_width = 0.25
    segmenter = SegmentationAlgorithm('quickshift', kernel_size=4,
                                      max_dist=200, ratio=0.2,
                                      random_seed=2024)
    # 获取所有分割区域的掩码图
    # segments = segmenter(X_test[4])
    # # #
    # # 显示分割后的图像
    # plt.imshow(segments, cmap='tab20')  # 使用不同的颜色显示不同区域
    # plt.title("Segmented Image with Region Labels")
    # plt.axis('off')
    # unique_segments = np.unique(segments)
    # for seg_id in unique_segments:
    #     # 获取当前区域的像素坐标
    #     y, x = np.where(segments == seg_id)
    #     # 在当前区域的中心位置标注编号
    #     plt.text(x.mean(), y.mean(), str(seg_id), color="white", fontsize=8, ha='center')
    #
    # plt.show()

    explainer = LimeImageExplainer(kernel_width=kernel_width, verbose=False, random_state=2024)
    #print("pred",explanation.local_pred)
    # print("exp",explanation.local_exp)
    #usedfeatures=explanation.used_features
    #print("usedfeatures",usedfeatures)
    # black_image4 = np.zeros_like(X_test[4])
    # # 逐个遍历分割区域
    #     # 正区域可视化
    #     masked_image = apply_mask(temp, mask, color=(255, 0, 0), alpha=0.4)
    #     ax1.imshow(masked_image.astype(np.uint8))  # 确保为 uint8 格式
    #     ax1.set_title('Positive Regions for {}'.format(4))
    #
    #     # 正负区域可视化
    #     temp, mask = explanation.get_image_and_mask(label=4, positive_only=False, hide_rest=False)
    #     inverse_mask = np.abs(mask-1)  # 翻转掩码，用于负区域可视化
    #     masked_image_neg = apply_mask(temp, inverse_mask, color=(0, 0, 255), alpha=0.4)
    #     ax2.imshow(masked_image_neg.astype(np.uint8))
    #     ax2.set_title('Positive/Negative Regions for {}'.format(4))
    # plt.show()
    # f1 = f"emotion6_pred_{j + 1}_mse.npy"
    #     np.save(f1, all_Q1)
    # 显示恢复后的图像
    # plt.imshow(black_image)
    # plt.title("Image with Segmented Regions Restored")
    # plt.axis('off')
    # plt.show()
    # black = [0, 0, 0]
    # X_test[2][segments == 29] = black


    # temp, mask = explanation.get_image_and_mask(label=3, positive_only=True, num_features=10, hide_rest=False)
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    #
    # # 正区域可视化
    # masked_image = apply_mask(temp, mask, color=(255, 0, 0), alpha=0.4)
    # ax1.imshow(masked_image.astype(np.uint8))  # 确保为 uint8 格式
    # ax1.set_title('Positive Regions for {}'.format(3))
    #
    # # 正负区域可视化
    # temp, mask = explanation.get_image_and_mask(label=3, positive_only=False, hide_rest=False)
    # inverse_mask = np.abs(mask-1)  # 翻转掩码，用于负区域可视化
    # masked_image_neg = apply_mask(temp, inverse_mask, color=(0, 0, 255), alpha=0.4)
    # ax2.imshow(masked_image_neg.astype(np.uint8))
    # ax2.set_title('Positive/Negative Regions for {}'.format(3))
    # plt.show()

    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    # positive_regions = label2rgb(mask, temp.astype(np.uint8), bg_label=0, alpha=0.4)
    # ax1.imshow(positive_regions, interpolation='nearest')
    # ax1.set_title('Positive Regions for {}'.format(3))
    # temp, mask = explanation.get_image_and_mask(label=3, positive_only=False, hide_rest=False)
    # positive_negative_regions = label2rgb(3 - mask, temp.astype(np.uint8), bg_label=0, alpha=0.4)
    # ax2.imshow(positive_negative_regions, interpolation='nearest')
    # ax2.set_title('Positive/Negative Regions for {}'.format(3))
    # plt.show()

    N_ROUNDS = int(os.environ.get("N_ROUNDS", "10"))
    s1 = 0
    s2 = 0
    s3 = 0
    s4 = 0
    s5 = 0
    s6 = 0
    d1 = []
    d2 = []
    d3 = []
    d4 = []
    d5 = []
    d6 = []
    for j in range(N_ROUNDS):
        all_Q1 = []
        for i in range(X_test.shape[0]):
            explanation = explainer.explain_instance(X_test[i], simple_rf_pipeline.predict, labels=list(range(7)),top_labels=None,hide_color=None, num_features=10, num_samples=100,
                                              batch_size=100, segmentation_fn=segmenter)
            # stock lime keeps only the last label in .local_pred, so rebuild the
            # full local prediction: intercept + sum of weights (all features present).
            Q1 = np.array([explanation.intercept[l] + sum(w for _, w in explanation.local_exp[l])
                           for l in range(7)])
            # Q1=softmax(Q1)
            print('1', metrics.kl_divergence1(pipe_pred_test[i], Q1))
            # Q = explanation.local_pred1
            # Q2 = [value[0] for value in Q.values()]
            #
            # # Q1=softmax(Q1)
            # print('2', metrics.kl_divergence(labels, Q2))
            all_Q1.append(Q1)
        # 保存每次循环产生的矩阵，这样以后直接使用
        f1 = f"EMOTION6_Q1_{j + 1}_PULIME.npy"
        np.save(f1, all_Q1)




        loaded_all_Q_1 = np.load(f1, allow_pickle=True)


        print(f"第{j + 1}轮忠诚度的chebyshev平均值", metrics.chebyshev(pipe_pred_test , loaded_all_Q_1))
        d1.append(metrics.chebyshev(pipe_pred_test , loaded_all_Q_1))
        s1 += metrics.chebyshev(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_chebyshev = np.array2string(metrics.chebyshev(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_chebyshev.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的chebyshev平均值:' + array_chebyshev)
            file.write('\n')

        print(f"第{j + 1}轮忠诚度的clark平均值", metrics.clark(pipe_pred_test , loaded_all_Q_1))
        d2.append(metrics.clark(pipe_pred_test , loaded_all_Q_1))
        s2 += metrics.clark(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_clark = np.array2string(metrics.clark(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_clark.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的clark平均值:' + array_clark)
            file.write('\n')

        print(f"第{j + 1}轮忠诚度的canberra平均值", metrics.canberra(pipe_pred_test , loaded_all_Q_1))
        d3.append(metrics.canberra(pipe_pred_test , loaded_all_Q_1))
        s3 += metrics.canberra(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_canberra = np.array2string(metrics.canberra(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_canberra.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的canberra平均值:' + array_canberra)
            file.write('\n')

        print(f"第{j + 1}轮忠诚度的kl平均值", metrics.kl_divergence(pipe_pred_test , loaded_all_Q_1))
        d4.append(metrics.kl_divergence(pipe_pred_test , loaded_all_Q_1))
        s4 += metrics.kl_divergence(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_kl = np.array2string(metrics.kl_divergence(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_kl.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的kl平均值:' + array_kl)
            file.write('\n')

        print(f"第{j + 1}轮忠诚度的cosine平均值", metrics.cosine(pipe_pred_test , loaded_all_Q_1))
        d5.append(metrics.cosine(pipe_pred_test , loaded_all_Q_1))
        s5 += metrics.cosine(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_cosine = np.array2string(metrics.cosine(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_cosine.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的cosine平均值:' + array_cosine)
            file.write('\n')

        print(f"第{j + 1}轮忠诚度的intersection平均值", metrics.intersection(pipe_pred_test , loaded_all_Q_1))
        d6.append(metrics.intersection(pipe_pred_test , loaded_all_Q_1))
        s6 += metrics.intersection(pipe_pred_test , loaded_all_Q_1)
        # 把numpy转成str
        array_intersection = np.array2string(metrics.intersection(pipe_pred_test , loaded_all_Q_1))
        with open(
                "results/PULIME_EMOTION6_faithfulness_intersection.txt",
                "a", encoding="utf-8") as file:
            file.write(f'第{j + 1}轮忠诚度的intersection平均值:' + array_intersection)
            file.write('\n')

    m1 = np.mean(d1)
    m2 = np.mean(d2)
    m3 = np.mean(d3)
    m4 = np.mean(d4)
    m5 = np.mean(d5)
    m6 = np.mean(d6)

    std1 = np.std(d1, ddof=1)
    std2 = np.std(d2, ddof=1)
    std3 = np.std(d3, ddof=1)
    std4 = np.std(d4, ddof=1)
    std5 = np.std(d5, ddof=1)
    std6 = np.std(d6, ddof=1)

    array_s1 = np.array2string(s1 / N_ROUNDS)
    array_s2 = np.array2string(s2 / N_ROUNDS)
    array_s3 = np.array2string(s3 / N_ROUNDS)
    array_s4 = np.array2string(s4 / N_ROUNDS)
    array_s5 = np.array2string(s5 / N_ROUNDS)
    array_s6 = np.array2string(s6 / N_ROUNDS)

    with open(
            "results/PULIME_EMOTION6_faithfulness_chebyshev.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的chebyshev平均值:' + array_s1)
        file.write('\n')
        file.write(f"{m1} ± {std1}")
        file.write('\n')

    with open(
            "results/PULIME_EMOTION6_faithfulness_clark.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的clark平均值:' + array_s2)
        file.write('\n')
        file.write(f"{m2} ± {std2}")
        file.write('\n')

    with open(
            "results/PULIME_EMOTION6_faithfulness_canberra.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的canberra平均值:' + array_s3)
        file.write('\n')
        file.write(f"{m3} ± {std3}")
        file.write('\n')

    with open(
            "results/PULIME_EMOTION6_faithfulness_kl.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的kl平均值:' + array_s4)
        file.write('\n')
        file.write(f"{m4} ± {std4}")
        file.write('\n')

    with open(
            "results/PULIME_EMOTION6_faithfulness_cosine.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的cosine平均值:' + array_s5)
        file.write('\n')
        file.write(f"{m5} ± {std5}")
        file.write('\n')

    with open(
            "results/PULIME_EMOTION6_faithfulness_intersection.txt",
            "a", encoding="utf-8") as file:
        file.write(f'{N_ROUNDS}轮忠诚度的intersection平均值:' + array_s6)
        file.write('\n')
        file.write(f"{m6} ± {std6}")
        file.write('\n')



