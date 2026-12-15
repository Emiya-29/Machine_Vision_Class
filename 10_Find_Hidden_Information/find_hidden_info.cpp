#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main()
{
    // 1. 读图
    Mat src = imread("image.png");
    if (src.empty())
    {
        cerr << "无法读取图片 image.png" << endl;
        return -1;
    }

    // 2. Gamma 矫正: 曝光不足(整体偏暗), gamma < 1 提亮暗部
    //    gamma = 0.3 时暗部细节被大幅增强, 隐藏的文字可显现
    double gamma = 0.3;

    // 3. 建立 256 项查找表, 一次性完成映射, 效率高
    Mat lut(1, 256, CV_8U);
    uchar* p = lut.ptr<uchar>(0);
    for (int i = 0; i < 256; i++)
    {
        p[i] = saturate_cast<uchar>(pow(i / 255.0, gamma) * 255.0);
    }

    Mat result;
    LUT(src, lut, result);

    // 4. 显示结果
    imshow("原图", src);
    imshow(format("Gamma 矫正 (gamma = %.2f)", gamma), result);

    // 5. 保存结果
    imwrite("gamma_result.png", result);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
