import cv2
import numpy as np

def detect_lines(image_path, save_result=True):
    """
    OpenCV 直线检测（概率霍夫变换）
    :param image_path: 输入图片路径
    :param save_result: 是否保存检测结果
    :return: 检测到的线段列表，可视化图片
    """
    # 1. 读取图片
    img = cv2.imread(image_path)

    img_copy = img.copy()  # 备份原图，用于绘制结果
    
    # 2. 图像预处理（核心：提取边缘，霍夫变换只识别边缘）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 灰度化
    blur = cv2.GaussianBlur(gray, (5, 5), 0)      # 高斯模糊去噪
    edges = cv2.Canny(blur, 50, 150)              # Canny边缘检测（核心步骤）
    
    # 3. 概率霍夫直线检测（最常用，返回线段端点）
    # 参数说明：
    # rho=1: 距离分辨率（像素）
    # theta=np.pi/180: 角度分辨率（1度）
    # threshold=50: 累加器阈值（值越大，检测的直线越可靠）
    # minLineLength=30: 最小线段长度（小于该值忽略）
    # maxLineGap=10: 线段最大间隔（间隔小于该值，视为同一条直线）
    lines = cv2.HoughLinesP(
        edges, 
        rho=1, 
        theta=np.pi / 180, 
        threshold=50,
        minLineLength=30,
        maxLineGap=10
    )
    
    # 4. 绘制检测到的直线
    line_count = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]  # 线段两个端点坐标
            cv2.line(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 红色线，宽度2
            line_count += 1
    
    # 5. 保存/显示结果
    if save_result:
        cv2.imwrite("line_detection_result.jpg", img_copy)
        cv2.imwrite("line_detection_edges.jpg", edges)  # 保存边缘图

    return lines, img_copy, edges

# ------------------- 调用示例 -------------------
if __name__ == "__main__":

    INPUT_IMAGE = "test_lines.jpg"
    
    # 执行直线检测
    lines, result_img, edge_img = detect_lines(INPUT_IMAGE)
    
    # 显示结果
    cv2.imshow("Original Image", cv2.imread(INPUT_IMAGE))
    cv2.imshow("Edge Detection", edge_img)
    cv2.imshow("Line Detection Result", result_img)
    
    # 按任意键关闭窗口
    cv2.waitKey(0)
    cv2.destroyAllWindows()
