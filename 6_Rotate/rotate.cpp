// 6_Rotate: 把倾斜的人物肖像照片转正, 并裁掉白色边框

#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <cmath>
#include <map>

using namespace cv;
using namespace std;

int main()
{
    Mat src = imread("image.png");
    if (src.empty()) { cerr << "无法读取图片 image.png" << endl; return -1; }

    // ---- 1. 检测照片外边框的直线 ----
    Mat gray, edges;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    Canny(gray, edges, 50, 150, 3);

    vector<Vec4i> linesP;
    HoughLinesP(edges, linesP, 1, CV_PI / 180, 60, 400, 20);

    // ---- 2. 排除图像自身黑框的边界线, 统计照片倾斜角 ----
    const int margin = 10;
    map<int, double> hist;
    for (const auto& l : linesP)
    {
        Point p1(l[0], l[1]), p2(l[2], l[3]);
        bool onImageBorder =
            (abs(p1.x - p2.x) < 3 && (p1.x < margin || p1.x > src.cols - margin)) ||
            (abs(p1.y - p2.y) < 3 && (p1.y < margin || p1.y > src.rows - margin));
        if (onImageBorder) continue;

        double deg = atan2(double(p2.y - p1.y), double(p2.x - p1.x)) * 180 / CV_PI;
        while (deg <= -45) deg += 90;
        while (deg > 45) deg -= 90;
        hist[cvRound(deg)] += norm(p2 - p1);
    }
    if (hist.empty()) { cerr << "未检测到照片边框" << endl; return -1; }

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
    cout << "照片倾斜角: " << tilt << " 度" << endl;

    // ---- 3. 围绕图像中心旋转摆正 ----
    //  图像坐标 y 轴向下, 顺时针倾斜 tilt 度, getRotationMatrix2D 传 tilt 即为顺时针旋转
    Point2f center(src.cols / 2.0f, src.rows / 2.0f);
    Mat M = getRotationMatrix2D(center, tilt, 1.0);

    double absCos = abs(M.at<double>(0, 0)), absSin = abs(M.at<double>(0, 1));
    int nw = cvRound(src.rows * absSin + src.cols * absCos);
    int nh = cvRound(src.rows * absCos + src.cols * absSin);
    M.at<double>(0, 2) += nw / 2.0 - center.x;
    M.at<double>(1, 2) += nh / 2.0 - center.y;

    Mat rotated;
    warpAffine(src, rotated, M, Size(nw, nh), INTER_LINEAR, BORDER_CONSTANT, Scalar(0, 0, 0));

    // ---- 4. 定位并裁剪照片内容区(去掉白色边框) ----
    //  摆正后照片是轴对齐的: 从四条边向内扫描, 跳过纯白/深色背景, 找到照片内容的边界
    Mat grayR;
    cvtColor(rotated, grayR, COLOR_BGR2GRAY);

    // 判断某像素是否属于"照片内容": 非纯白(白框) 且 非极暗(黑背景)
    auto isContent = [&](int y, int x) {
        int v = grayR.at<uchar>(y, x);
        return v > 25 && v < 235;
    };

    // 每行/每列统计内容像素数, 内容像素超过该行/列长度一半才算内容行/列
    vector<int> rowCnt(rotated.rows, 0), colCnt(rotated.cols, 0);
    for (int y = 0; y < rotated.rows; y++)
        for (int x = 0; x < rotated.cols; x++)
            if (isContent(y, x)) { rowCnt[y]++; colCnt[x]++; }

    int top = 0, bottom = rotated.rows - 1;
    while (top < bottom && rowCnt[top] < rotated.cols * 0.5) top++;
    while (bottom > top && rowCnt[bottom] < rotated.cols * 0.5) bottom--;

    int left = 0, right = rotated.cols - 1;
    while (left < right && colCnt[left] < rotated.rows * 0.5) left++;
    while (right > left && colCnt[right] < rotated.rows * 0.5) right--;

    // 再向内收几像素, 彻底去掉残留的白框边缘
    int inset = 4;
    Rect crop(left + inset, top + inset,
              max(1, right - left + 1 - 2 * inset),
              max(1, bottom - top + 1 - 2 * inset));
    crop &= Rect(0, 0, rotated.cols, rotated.rows);
    Mat corrected = rotated(crop).clone();
    cout << "照片区域: x=" << crop.x << " y=" << crop.y
         << " w=" << crop.width << " h=" << crop.height << endl;

    // ---- 5. 保存结果 ----
    filesystem::create_directories("result");
    imwrite("result/edges.png", edges);
    imwrite("result/rotated.png", rotated);
    imwrite("result/corrected.png", corrected);
    cout << "结果已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("旋转后", rotated);
    imshow("摆正结果", corrected);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
