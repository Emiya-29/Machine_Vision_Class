// 8_Gamma_Correct: gamma 矫正
//  逐像素法: 归一化 -> Output = In^gamma -> 还原到 [0,255]
//  查表法  : 预先建立 256 项 Lut, 像素值直接查表

#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

using namespace cv;
using namespace std;

int main()
{
    Mat src = imread("image.png");
    if (src.empty()) { cerr << "无法读取图片 image.png" << endl; return -1; }

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    const double gamma_ = 2.2; // gamma 值

    // ---- 方法一: 遍历所有像素 ----
    Mat out1 = gray.clone();
    for (int y = 0; y < out1.rows; y++)
    {
        for (int x = 0; x < out1.cols; x++)
        {
            double in = out1.at<uchar>(y, x) / 255.0; // 1. 归一化到 [0,1]
            double output = pow(in, gamma_);          // 2. Output = In^gamma
            out1.at<uchar>(y, x) = saturate_cast<uchar>(output * 255); // 3. 还原
        }
    }

    // ---- 方法二: 查表法 ----
    uchar Lut[256];
    for (int i = 0; i < 256; i++)
    {
        double in = i / 255.0;                    // 1. 下标值归一化到 [0,1]
        double output = pow(in, gamma_);          // 2. Output = In^gamma
        Lut[i] = saturate_cast<uchar>(output * 255); // 3. Lut[i] = Output*255
    }

    Mat out2 = gray.clone();
    for (int y = 0; y < out2.rows; y++)
        for (int x = 0; x < out2.cols; x++)
            out2.at<uchar>(y, x) = Lut[out2.at<uchar>(y, x)]; // 直接查表

    imshow("src", gray);
    imshow("per-pixel", out1);
    imshow("lut", out2);
    waitKey(0);
    return 0;
}
