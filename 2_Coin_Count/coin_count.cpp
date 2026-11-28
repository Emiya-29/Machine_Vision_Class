// Coin_Count: 硬币计数
// 思路: 灰度化 -> 中值滤波去噪(背景有椒盐噪声) -> OTSU 阈值分割(硬币为亮色) ->
//       形态学开运算去噪 -> 连通域分析 -> 面积过滤 -> 计数标注
// 编译: 见 .vscode/tasks.json, 或
//   g++ coin_count.cpp -o coin_count.exe -ID:\opencv4.6\opencv\build\include -LD:\opencv4.6\opencv\build\x64\mingw\lib -lopencv_world460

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

    // 2. 灰度化 + 中值滤波(能有效去除背景椒盐噪声并保留边缘)
    Mat gray, denoised;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    medianBlur(gray, denoised, 7);

    // 3. OTSU 阈值分割: 硬币为亮色前景
    Mat binary;
    threshold(denoised, binary, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // 4. 形态学开运算: 去除残留的小噪声点
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
    Mat opened;
    morphologyEx(binary, opened, MORPH_OPEN, kernel, Point(-1, -1), 2);

    // 5. 连通域分析
    Mat labels, stats, centroids;
    int numLabels = connectedComponentsWithStats(opened, labels, stats, centroids, 8, CV_32S);

    // 6. 按面积过滤噪声, 统计硬币数量并标注
    Mat result = src.clone();
    int count = 0;
    for (int i = 1; i < numLabels; i++)   // 0 为背景
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        if (area < 1000)                   // 过滤小噪声
            continue;

        count++;

        Rect box(stats.at<int>(i, CC_STAT_LEFT),
                 stats.at<int>(i, CC_STAT_TOP),
                 stats.at<int>(i, CC_STAT_WIDTH),
                 stats.at<int>(i, CC_STAT_HEIGHT));
        // 用外接圆中心标注
        Point center(centroids.at<double>(i, 0), centroids.at<double>(i, 1));
        circle(result, center, 5, Scalar(0, 0, 255), -1);
        rectangle(result, box, Scalar(0, 255, 0), 2);
        putText(result, to_string(count),
                Point(center.x + 10, center.y + 10),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 0), 2);

        cout << "硬币 " << count << ": 面积=" << area
             << " 位置=(" << center.x << "," << center.y << ")" << endl;
    }

    // 7. 输出并显示结果
    cout << "\n========== 硬币总数: " << count << " ==========" << endl;
    putText(result, "Count: " + to_string(count), Point(20, 40),
            FONT_HERSHEY_SIMPLEX, 1.2, Scalar(0, 0, 255), 3);

    // 8. 保存结果到 result 文件夹(不存在则自动创建)
    filesystem::create_directories("result");
    imwrite("result/binary.png", binary);
    imwrite("result/result.png", result);
    cout << "结果图片已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("二值化", binary);
    imshow("开运算", opened);
    imshow("计数结果", result);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
