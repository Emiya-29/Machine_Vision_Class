// 7_Rotate_Book: 把书本摆正并裁剪出书本区域
// 思路:
//   1) Canny 边缘检测 -> 概率霍夫直线变换, 提取书本外轮廓的长直边
//   2) 按"角度 x 长度"加权统计主方向, 得到书本倾斜角(排除桌面木纹的短干扰线)
//   3) 围绕书本中心旋转摆正
//   4) 用颜色分割(蓝色封面上 HSV)定位书本, 裁剪保存
#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <cmath>
#include <map>

using namespace cv;
using namespace std;

int main()
{
    Mat src = imread("image.jpg");
    if (src.empty())
    {
        cerr << "无法读取图片 image.jpg" << endl;
        return -1;
    }

    // ---- 1. 边缘检测 + 霍夫直线 ----
    Mat gray, edges;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(5, 5), 1.5);
    Canny(gray, edges, 50, 150, 3);

    // 书本边缘远长于桌面木纹, minLineLength 设大以排除木纹
    vector<Vec4i> linesP;
    HoughLinesP(edges, linesP, 1, CV_PI / 180, 60, 150, 25);
    cout << "检测到长线段: " << linesP.size() << " 条" << endl;

    // ---- 2. 统计主方向 ----
    //  书本是矩形: 对边平行, 邻边垂直. 角度归一化到 (-45,45] 后, 两组边会合到一起
    map<int, double> hist;
    for (const auto& l : linesP)
    {
        Point p1(l[0], l[1]), p2(l[2], l[3]);
        double deg = atan2(double(p2.y - p1.y), double(p2.x - p1.x)) * 180 / CV_PI;
        while (deg <= -45) deg += 90;
        while (deg > 45) deg -= 90;
        hist[cvRound(deg)] += norm(p2 - p1);
    }
    if (hist.empty())
    {
        cerr << "未检测到书本边缘" << endl;
        return -1;
    }

    int bestBin = 0; double bestW = 0;
    for (const auto& h : hist)
        if (h.second > bestW) { bestW = h.second; bestBin = h.first; }

    // 峰值邻域长度加权, 得到亚度精度
    double sum = 0, weight = 0;
    for (int d = bestBin - 3; d <= bestBin + 3; d++)
    {
        auto it = hist.find(d);
        if (it != hist.end()) { sum += d * it->second; weight += it->second; }
    }
    double tilt = sum / weight;
    cout << "书本倾斜角: " << tilt << " 度" << endl;

    // ---- 3. 用颜色分割定位书本中心(蓝色封面) ----
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    Mat blueMask;
    // 蓝色封面: H 在 90~130 之间(OpenCV H 范围 0~180)
    inRange(hsv, Scalar(85, 60, 40), Scalar(135, 255, 255), blueMask);
    // 形态学闭运算填补封面内部的白色图案/文字
    morphologyEx(blueMask, blueMask, MORPH_CLOSE,
                 getStructuringElement(MORPH_RECT, Size(31, 31)), Point(-1, -1), 3);

    vector<vector<Point>> cs;
    findContours(blueMask, cs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (cs.empty())
    {
        cerr << "未定位到书本区域" << endl;
        return -1;
    }
    int maxIdx = 0; double maxA = 0;
    for (size_t i = 0; i < cs.size(); i++)
    {
        double a = contourArea(cs[i]);
        if (a > maxA) { maxA = a; maxIdx = (int)i; }
    }
    RotatedRect bookRect = minAreaRect(cs[maxIdx]);
    cout << "书本中心: (" << bookRect.center.x << "," << bookRect.center.y
         << ")  尺寸: " << bookRect.size.width << "x" << bookRect.size.height << endl;

    // ---- 4. 围绕书本中心旋转摆正 ----
    Point2f center = bookRect.center;
    Mat M = getRotationMatrix2D(center, tilt, 1.0);

    // 放大画布避免切角
    double absCos = abs(M.at<double>(0, 0)), absSin = abs(M.at<double>(0, 1));
    int nw = cvRound(src.rows * absSin + src.cols * absCos);
    int nh = cvRound(src.rows * absCos + src.cols * absSin);
    M.at<double>(0, 2) += nw / 2.0 - center.x;
    M.at<double>(1, 2) += nh / 2.0 - center.y;

    Mat rotated;
    warpAffine(src, rotated, M, Size(nw, nh), INTER_LINEAR, BORDER_CONSTANT, Scalar(0, 0, 0));

    // ---- 5. 掩膜抠图: 分割出整本书(而非仅蓝色部分), 书本外置黑后裁剪 ----
    //  步骤: 蓝/白封面 -> 与桌面(木纹浅黄)做颜色差分, 得到完整书体掩膜
    Mat hsvR;
    cvtColor(rotated, hsvR, COLOR_BGR2HSV);
    Mat maskAll;
    // 5.1 只取蓝色封面: 桌面是浅黄木纹(H偏小), 蓝色封面的 H 在 85~140
    inRange(hsvR, Scalar(85, 50, 40), Scalar(140, 255, 255), maskAll);

    // 5.2 大核闭运算把封面内部的白色图案/文字缝隙全部填平, 得到完整书体形状
    //     (核必须大于封面内部最大孔洞的尺寸)
    morphologyEx(maskAll, maskAll, MORPH_CLOSE,
                 getStructuringElement(MORPH_RECT, Size(151, 151)), Point(-1, -1), 2);

    // 5.4 取最大连通域并填充内部孔洞 -> 完整的书体掩膜
    cs.clear();
    findContours(maskAll, cs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (cs.empty())
    {
        cerr << "旋转后未定位到书本" << endl;
        return -1;
    }
    maxIdx = 0; maxA = 0;
    for (size_t i = 0; i < cs.size(); i++)
    {
        double a = contourArea(cs[i]);
        if (a > maxA) { maxA = a; maxIdx = (int)i; }
    }
    // 5.5 凸包补全: 蓝色分割漏掉的浅色图案会在轮廓上形成凹口,
    //     书本是凸的矩形, 取凸包可填平所有凹口, 得到完整书体
    vector<vector<Point>> hulls(1);
    convexHull(cs[maxIdx], hulls[0]);
    Mat bookMask = Mat::zeros(rotated.size(), CV_8U);
    drawContours(bookMask, hulls, 0, Scalar(255), FILLED);

    // 5.6 向内收缩: 凸包/蓝色边缘会略微超出书本真实边界, 收缩掉确保木纹完全去除
    erode(bookMask, bookMask, getStructuringElement(MORPH_RECT, Size(13, 13)));

    // 5.6 抠图: 书本外区域置黑
    Mat masked;
    rotated.copyTo(masked, bookMask);

    // 5.7 按掩膜边界裁剪
    Rect crop = boundingRect(bookMask);
    crop &= Rect(0, 0, rotated.cols, rotated.rows);
    Mat corrected = masked(crop).clone();
    cout << "摆正后书本尺寸: " << corrected.cols << " x " << corrected.rows << endl;

    // ---- 6. 保存结果 ----
    filesystem::create_directories("result");
    imwrite("result/edges.png", edges);
    imwrite("result/blue_mask.png", blueMask);
    imwrite("result/book_mask.png", bookMask);
    imwrite("result/rotated.png", rotated);
    imwrite("result/book_corrected.png", corrected);
    cout << "结果已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("边缘检测", edges);
    imshow("蓝色分割", blueMask);
    imshow("摆正结果", corrected);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
