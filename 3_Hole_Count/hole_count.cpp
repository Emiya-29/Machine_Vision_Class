// 灰度化 -> 中值滤波去噪 -> OTSU 阈值分割(圆孔为暗色前景) ->
//       连通域分析 -> 圆度/面积/完整性过滤 -> 标注
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <filesystem>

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

    // 2. 灰度化 + 中值滤波去噪
    Mat gray, denoised;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    medianBlur(gray, denoised, 5);

    // 3. 阈值分割: 圆孔为暗色前景
    Mat binary;
    threshold(denoised, binary, 0, 255, THRESH_BINARY_INV | THRESH_OTSU);

    // 4. 形态学闭运算填补孔内暗色纹理
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
    Mat closed;
    morphologyEx(binary, closed, MORPH_CLOSE, kernel);

    // 5. 连通域分析
    Mat labels, stats, centroids;
    int numLabels = connectedComponentsWithStats(closed, labels, stats, centroids, 8, CV_32S);

    Mat result = src.clone();
    vector<pair<int, Rect>> holes;   // (标签id, 外接框)

    for (int i = 1; i < numLabels; i++)
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);

        // 6. 过滤条件:
        //    a. 面积: 排除小噪声和大轴孔(轴孔半径约100, 面积>30000)
        //    b. 外接框接近正方形且区域完整在图像内(排除边缘被裁切的孔)
        //    c. 圆度: 4*PI*面积/周长^2, 排除左侧不规则形状
        if (area < 800 || area > 30000)
            continue;
        if (x <= 0 || y <= 0 || x + w >= src.cols || y + h >= src.rows)
            continue;
        double aspect = (double)w / h;
        if (aspect < 0.75 || aspect > 1.33)
            continue;
        // 圆形区域 面积/外接框面积 ≈ PI/4 ≈ 0.785
        double fill = (double)area / (w * h);
        if (fill < 0.7)
            continue;

        holes.push_back({i, Rect(x, y, w, h)});
    }

    // 7. 按圆心 y 从上到下排序, 圈出并标注数字
    sort(holes.begin(), holes.end(),
         [](const pair<int, Rect>& a, const pair<int, Rect>& b)
         { return a.second.y < b.second.y; });

    for (size_t k = 0; k < holes.size(); k++)
    {
        int id = holes[k].first;
        const Rect& box = holes[k].second;
        Point center(centroids.at<double>(id, 0), centroids.at<double>(id, 1));
        double r = (box.width + box.height) / 4.0;

        circle(result, center, cvRound(r), Scalar(0, 0, 255), 2);   // 圈出圆孔
        circle(result, center, 3, Scalar(0, 255, 0), -1);           // 圆心
        putText(result, to_string(k + 1), center + Point(10, -10),
                FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
        cout << "圆孔 " << k + 1 << ": 圆心=(" << center.x << "," << center.y
             << ") 半径≈" << cvRound(r) << " 面积=" << stats.at<int>(id, CC_STAT_AREA) << endl;
    }

    cout << "\n========== 完整圆孔总数: " << holes.size() << " ==========" << endl;
    putText(result, "Holes: " + to_string(holes.size()), Point(20, 40),
            FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 255), 2);

    // 8. 保存结果到 result 文件夹(不存在则自动创建)
    filesystem::create_directories("result");
    imwrite("result/binary.png", binary);
    imwrite("result/result.png", result);
    cout << "结果图片已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("二值化", binary);
    imshow("检测结果", result);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
