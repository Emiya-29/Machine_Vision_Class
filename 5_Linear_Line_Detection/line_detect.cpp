// 5_Linear_Line_Detection: 霍夫直线检测, 检测出零件的 5 条主要直线
#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <map>

using namespace cv;
using namespace std;

int main()
{
    // 1. 读图
    Mat src = imread("image.jpg");
    if (src.empty())
    {
        cerr << "无法读取图片 image.jpg" << endl;
        return -1;
    }

    // 2. 灰度化 + 高斯滤波
    Mat gray, edges;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(3, 3), 1);

    // 3. Canny 边缘检测
    Canny(gray, edges, 40, 120, 3);

    // 4. 概率霍夫直线变换: 检出大量候选线段
    vector<Vec4i> linesP;
    HoughLinesP(edges, linesP, 1, CV_PI / 180, 8, 6, 4);
    cout << "候选线段数: " << linesP.size() << endl;

    // 5. 按 (角度量化, 法向距离量化) 分组合并共线线段, 统计每组票数
    // 5. 概率霍夫得到候选线段后, 做真正的共线合并:
    //    若两条线段角度差 < 5度 且 一条的中点到另一条所在直线的距离 < 3px, 则合并
    struct Seg { double angle; Vec4i l; int votes; };
    vector<Seg> segs;
    for (const auto& l : linesP)
    {
        double angle = atan2(l[3] - l[1], l[2] - l[0]);
        int len = norm(Point(l[2] - l[0], l[3] - l[1]));
        segs.push_back({angle, l, len});
    }

    bool merged = true;
    while (merged)
    {
        merged = false;
        for (size_t i = 0; i < segs.size() && !merged; i++)
            for (size_t j = i + 1; j < segs.size() && !merged; j++)
            {
                double da = abs(segs[i].angle - segs[j].angle) * 180 / CV_PI;
                if (da > 90) da = 180 - da;
                if (da >= 5) continue;
                // 线段 j 的中点到线段 i 所在直线的距离
                double dx = cos(segs[i].angle), dy = sin(segs[i].angle);
                Point2d mid((segs[j].l[0] + segs[j].l[2]) / 2.0,
                            (segs[j].l[1] + segs[j].l[3]) / 2.0);
                Point2d p(segs[i].l[0], segs[i].l[1]);
                double dist = abs((mid - p).x * dy - (mid - p).y * dx);
                if (dist >= 3) continue;
                // 合并: 取两端点的外包范围作为新线段
                vector<Point> pts = {{segs[i].l[0], segs[i].l[1]},
                                     {segs[i].l[2], segs[i].l[3]},
                                     {segs[j].l[0], segs[j].l[1]},
                                     {segs[j].l[2], segs[j].l[3]}};
                Vec4i nl = {pts[0].x, pts[0].y, pts[0].x, pts[0].y};
                for (const auto& q : pts)   // 取离线段 i 两端最远的投影点
                {
                    double t1 = (Point2d(nl[0], nl[1]) - p).dot(Point2d(dx, dy));
                    double t2 = (Point2d(q.x, q.y) - p).dot(Point2d(dx, dy));
                    if (t2 < t1) { nl[0] = q.x; nl[1] = q.y; }
                    t1 = (Point2d(nl[2], nl[3]) - p).dot(Point2d(dx, dy));
                    if (t2 > t1) { nl[2] = q.x; nl[3] = q.y; }
                }
                segs[i] = {segs[i].angle, nl, segs[i].votes + segs[j].votes};
                segs.erase(segs.begin() + j);
                merged = true;
            }
    }

    // 6. 筛选出目标 5 条直线:
    //    水平线(|角度|<30度)取票数前 4 -> 零件上边框/下边框/方孔上边缘/下边缘
    //    竖直线(|角度|>=70度)取中点最靠右的一条 -> 零件右侧竖直边
    vector<Seg> horizontal, vertical;
    for (const auto& s : segs)
    {
        double a = abs(s.angle) * 180 / CV_PI;
        if (a > 90) a = 180 - a;
        if (a < 30) horizontal.push_back(s);
        else if (a >= 70) vertical.push_back(s);
    }
    sort(horizontal.begin(), horizontal.end(),
         [](const Seg& a, const Seg& b) { return a.votes > b.votes; });
    if (horizontal.size() > 4) horizontal.resize(4);

    vector<Seg> selected;
    if (!vertical.empty())
    {
        // 竖直线中选中点 x 最大的(最靠右的) = 零件右侧边
        auto it = max_element(vertical.begin(), vertical.end(),
            [](const Seg& a, const Seg& b)
            { return (a.l[0] + a.l[2]) < (b.l[0] + b.l[2]); });
        selected.push_back(*it);
    }
    selected.insert(selected.end(), horizontal.begin(), horizontal.end());

    // 7. 在图上用黄色粗线描出各条主线的真实线段范围(不延长)
    Mat result = src.clone();
    for (size_t i = 0; i < selected.size(); i++)
    {
        Vec4i l = selected[i].l;
        line(result, Point(l[0], l[1]), Point(l[2], l[3]),
             Scalar(0, 255, 255), 2, LINE_AA);
        cout << "直线 " << i + 1 << ": 票数=" << selected[i].votes
             << " (" << l[0] << "," << l[1] << ")-(" << l[2] << "," << l[3] << ")" << endl;
    }

    cout << "\n========== 检测出主线数量: " << selected.size() << " ==========" << endl;

    // 8. 保存结果到 result 文件夹
    filesystem::create_directories("result");
    imwrite("result/edges.png", edges);          // Canny 边缘图
    imwrite("result/lines_all.png", [&]{         // 全部候选线段
        Mat m = src.clone();
        for (const auto& l : linesP) line(m, Point(l[0], l[1]), Point(l[2], l[3]), Scalar(0, 255, 0), 1);
        return m; }());
    imwrite("result/lines_main5.png", result);   // 5 条主直线
    cout << "结果图片已保存到 result/ 文件夹" << endl;

    imshow("原图", src);
    imshow("Canny边缘", edges);
    imshow("5条主直线", result);
    waitKey(0);
    destroyAllWindows();
    return 0;
}
