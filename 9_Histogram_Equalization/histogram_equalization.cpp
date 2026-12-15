// 9_Histogram_Equalization: 直方图均衡化
// 背景:
//   OpenCV 的 equalizeHist 只能处理 8 位单通道图像.
//   本程序封装了一个对 3 通道彩色图像进行直方图均衡的函数,
//   提供两种策略:
//     策略1: BGR 三个通道各自独立均衡 (对比度最强, 但颜色可能偏移)
//     策略2: 转 LAB 颜色空间, 只均衡亮度通道 L (颜色保持自然, 推荐)
#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

using namespace cv;
using namespace std;

// ---------------- 对 3 通道图像的直方图均衡 ----------------
// 参数:
//   src: 输入图像, 8 位 3 通道 (CV_8UC3)
//   dst: 输出图像, 与输入同尺寸同类型
//   useLab: true  -> LAB 空间只均衡亮度通道 (颜色不失真, 推荐)
//           false -> BGR 三通道分别独立均衡
Mat equalizeHistColor(const Mat& src, bool useLab = true)
{
    Mat dst;
    if (useLab)
    {
        // 策略2: LAB 空间, L 是亮度通道, a/b 是颜色通道
        Mat lab, ch[3];
        cvtColor(src, lab, COLOR_BGR2Lab);
        split(lab, ch);
        equalizeHist(ch[0], ch[0]);   // 只对亮度 L 均衡, 颜色不变
        merge(ch, 3, lab);
        cvtColor(lab, dst, COLOR_Lab2BGR);
    }
    else
    {
        // 策略1: BGR 三通道分别均衡
        Mat ch[3];
        split(src, ch);
        for (int i = 0; i < 3; i++)
            equalizeHist(ch[i], ch[i]);
        merge(ch, 3, dst);
    }
    return dst;
}

// 灰度图 + 原始单通道均衡, 用于对照
int main()
{
    Mat src = imread("image.png");
    if (src.empty())
    {
        cerr << "无法读取图片 image.png" << endl;
        return -1;
    }

    // ---- 0. 灰度图均衡 (原函数本身支持单通道) ----
    Mat gray, grayEq;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    equalizeHist(gray, grayEq);          // 0.输入 8位单通道  1.输出同尺寸同类型

    // ---- 1. 彩色图均衡: 两种策略 ----
    Mat bgrEq   = equalizeHistColor(src, false);  // BGR 分别均衡
    Mat labEq   = equalizeHistColor(src, true);   // LAB 亮度均衡(推荐)

    // ---- 2. 画灰度直方图对照 (均衡前 vs 均衡后) ----
    const int histW = 512, histH = 300;
    float range[] = { 0, 256 };
    const float* hr = range;
    int bins = 256;
    Mat histBefore, histAfter;
    calcHist(&gray, 1, 0, Mat(), histBefore, 1, &bins, &hr);
    calcHist(&grayEq, 1, 0, Mat(), histAfter, 1, &bins, &hr);
    normalize(histBefore, histBefore, 0, histH, NORM_MINMAX);
    normalize(histAfter, histAfter, 0, histH, NORM_MINMAX);

    Mat canvas = Mat::zeros(histH, histW * 2, CV_8UC3);
    for (int i = 1; i < bins; i++)
    {
        line(canvas, Point((i - 1) * 2, histH - cvRound(histBefore.at<float>(i - 1))),
                     Point(i * 2, histH - cvRound(histBefore.at<float>(i))),
             Scalar(200, 200, 200), 1, LINE_AA);
        line(canvas, Point(histW + (i - 1) * 2, histH - cvRound(histAfter.at<float>(i - 1))),
                     Point(histW + i * 2, histH - cvRound(histAfter.at<float>(i))),
             Scalar(100, 200, 100), 1, LINE_AA);
    }
    putText(canvas, "before", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 255, 255));
    putText(canvas, "after", Point(histW + 10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(100, 255, 100));

    // ---- 3. 保存结果 ----
    filesystem::create_directories("result");
    imwrite("result/gray_eq.png", grayEq);
    imwrite("result/color_bgr_eq.png", bgrEq);
    imwrite("result/color_lab_eq.png", labEq);
    imwrite("result/histogram.png", canvas);
    cout << "结果已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("灰度均衡", grayEq);
    imshow("彩色均衡-BGR分别", bgrEq);
    imshow("彩色均衡-LAB亮度(推荐)", labEq);
    imshow("直方图对比", canvas);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
