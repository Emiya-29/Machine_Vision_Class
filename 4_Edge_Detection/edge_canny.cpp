// 4_Edge_Detection: Canny 算子边缘检测
// 思路: 灰度化 -> 高斯滤波平滑 -> Canny 边缘检测 -> 结果保存到 result 文件夹
// 运行时可通过两个滑动条实时调节阈值 (低阈值 low / 高阈值 high)
#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

using namespace cv;
using namespace std;

Mat src, gray, edges;
int low = 50, high = 150;

// Canny 回调: 根据滑动条的阈值重新计算边缘并保存
void onTrack(int, void*)
{
    int lo = getTrackbarPos("低阈值", "Canny 边缘检测");
    int hi = getTrackbarPos("高阈值", "Canny 边缘检测");
    Canny(gray, edges, lo, hi, 3, false);
    imwrite("result/canny.png", edges);
    imshow("Canny 边缘检测", edges);
}

int main()
{
    // 1. 读图
    Mat src = imread("image.jpg");
    if (src.empty())
    {
        cerr << "无法读取图片 image.jpg" << endl;
        return -1;
    }

    // 2. 灰度化 + 高斯滤波平滑(抑制噪声, 避免检测出伪边缘)
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(5, 5), 1.5);

    // 3. 创建 result 文件夹
    filesystem::create_directories("result");

    // 4. Canny 边缘检测 (滞后阈值: 高:低 ≈ 2:1~3:1), 保存默认阈值结果
    Mat edgesDefault;
    Canny(gray, edgesDefault, 50, 150, 3, false);
    imwrite("result/canny_default.png", edgesDefault);

    // 5. 边缘叠加显示: 边缘用红色标在原图上, 更直观
    Mat overlay = src.clone();
    for (int y = 0; y < edgesDefault.rows; y++)
        for (int x = 0; x < edgesDefault.cols; x++)
            if (edgesDefault.at<uchar>(y, x) > 0)
                overlay.at<Vec3b>(y, x) = Vec3b(0, 0, 255);
    imwrite("result/edge_overlay.png", overlay);
    imwrite("result/gray.png", gray);

    cout << "Canny 边缘检测完成, 结果已保存到 result/ 文件夹:" << endl;
    cout << "  - canny_default.png  默认阈值(50,150)边缘图" << endl;
    cout << "  - edge_overlay.png   边缘叠加原图" << endl;
    cout << "  - gray.png           灰度图" << endl;

    // 6. 滑动条实时调节阈值, 调好后自动覆盖保存 result/canny.png
    namedWindow("Canny 边缘检测", WINDOW_NORMAL);
    createTrackbar("低阈值", "Canny 边缘检测", nullptr, 500, onTrack);
    createTrackbar("高阈值", "Canny 边缘检测", nullptr, 500, onTrack);
    onTrack(0, nullptr);

    imshow("原图", src);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
