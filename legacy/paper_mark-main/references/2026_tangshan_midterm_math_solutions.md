# 2026—2027 唐山高三期中考试（数学）· 题面与参考答案

> 本文件由人工整理，用于辅助识别学生答题卡上的手写内容。
> **它只用来确认符号与式子的正确写法，绝不能替换学生实际写错的内容。**

## 0. 试卷与答题卡概况

- 试卷：共 4 页，满分 150 分，考试时间 120 分钟。
- 题型分布：单选 8 题（1—8，每题 5 分，共 40 分）；多选 3 题（9—11，每题 6 分，共 18 分）；
  填空 3 题（12—14，每题 5 分，共 15 分）；解答 5 题（15—19，共 77 分）。
- 答题卡：A4 横向，一页并排三栏。正面第 1 栏为姓名/考号/班级、选择题填涂、填空题 12—14；
  第 2 栏为 15 题解答；第 3 栏为 16 题解答。背面第 1 栏为 17 题；第 2 栏为 18 题；第 3 栏为 19 题。
- 答题卡上的「注意事项」「准考证号」「考场座位号」等为印刷体，学生手写部分只有姓名、
  班级、考号数字、填空答案与各题解答过程。

## 1. 客观题答案

- 单选 1—8、多选 9—11：答题卡上只有填涂方框，**没有手写内容**，识别阶段不需要答案，此处不列。
- 填空 12—14 的参考答案见下。

## 2. 填空题（每题 5 分）

**12.** 已知向量 $\vec a=(-1,2)$，则与向量 $\vec a$ 同向的单位向量为 ______。

- 参考答案：$\left(-\dfrac{\sqrt5}{5},\dfrac{2\sqrt5}{5}\right)$，也可写作 $-\dfrac{\sqrt5}{5}\vec i+\dfrac{2\sqrt5}{5}\vec j$ 或 $\dfrac{\vec a}{|\vec a|}$。

**13.** 已知 $\alpha\in(0,\pi)$，且 $\sin\left(\alpha-\dfrac{\pi}{3}\right)=\dfrac{\sqrt5}{5}$，则 $\sin\left(2\alpha-\dfrac{\pi}{6}\right)=$ ______。

- 参考答案：$\dfrac{3}{5}$。
- 关键：设 $\beta=\alpha-\dfrac{\pi}{3}$，则 $2\alpha-\dfrac{\pi}{6}=2\beta+\dfrac{\pi}{2}$，故原式 $=\cos 2\beta=1-2\sin^2\beta=\dfrac{3}{5}$。

**14.** $\triangle ABC$ 中，$AB=3AC$，点 $D$ 在 $BC$ 边上，$BD=3CD$，$S_{\triangle ABC}=\dfrac{3}{2}$，
当 $BC$ 最短时，$\dfrac{AD}{AC}=$ ______。

- 参考答案：$\dfrac{3\sqrt5}{5}$。
- 关键：设 $AC=x$，$BC=y$，则 $y^2=x^2(10-6\cos A)$ 且 $x^2\sin A=1$，
  $BC$ 最短时 $\cos A=\dfrac{3}{5}$，此时 $x^2=\dfrac54$，由斯特瓦尔特定理得 $AD^2=3x^2-\dfrac{3}{16}y^2=\dfrac94$，
  故 $\dfrac{AD}{AC}=\dfrac{3/2}{\sqrt5/2}=\dfrac{3\sqrt5}{5}$。

## 3. 解答题

### 15.（本题满分 13 分）

已知集合 $A=\{x\in R\mid |x-2|<3\}$，集合 $B=\{x\in R\mid x^2+x<a^2-a\}$。

(1) 若存在 $x_0\in A$，使得 $B=\varnothing$，求 $a$ 的取值范围；

(2) 若「$x\in A$」是「$x\in B$」的充分不必要条件，求实数 $a$ 的取值范围。

- 参考结论：
  - $A=(-1,5)$。
  - $x^2+x=\left(x+\dfrac12\right)^2-\dfrac14\ge-\dfrac14$，故 $B=\varnothing\iff a^2-a\le-\dfrac14\iff\left(a-\dfrac12\right)^2\le0\iff a=\dfrac12$。
  - **(1)** 按原卷字面（$B=\varnothing$）：$a=\dfrac12$。若按「存在 $x_0\in A$ 使 $x_0\in B$」理解，
    则需 $B\cap A\ne\varnothing$，即 $a^2-a>-\dfrac14$，即 $a\ne\dfrac12$（原卷此处表述疑似笔误）。
  - **(2)** $A\subseteqq B$ 且 $A\ne B$，需 $a^2-a\ge\max\limits_{x\in(-1,5)}(x^2+x)=30$，
    即 $a^2-a-30\ge0$，解得 $a\le-5$ 或 $a\ge6$。

### 16.（本题满分 15 分）

在 $\triangle ABC$ 中，内角 $A,B,C$ 所对的边分别是 $a,b,c$，$\cos A=\dfrac23$，
$\vec m=(c,a)$，$\vec n=(a,b)$，$\vec m=\lambda\vec n$。

(1) 求 $\sin B\cdot\sin C$ 的值；
(2) 求证：$\triangle ABC$ 为钝角三角形；
(3) 若 $a=3$，求 $\triangle ABC$ 的周长。

- 参考结论：
  - 由 $\vec m\parallel\vec n$ 得 $c=\lambda a,\ a=\lambda b$，故 $b=\dfrac{a^2}{c}$，即 $bc=a^2$。
  - 由 $\cos A=\dfrac23$ 得 $\sin A=\dfrac{\sqrt5}{3}$。
  - **(1)** $\sin B\sin C=\dfrac{bc}{4R^2}=\dfrac{a^2}{4R^2}=\sin^2A=\dfrac59$。
  - **(2)** 记 $t=\dfrac{c^2}{a^2}$，由余弦定理与 $b=\dfrac{a^2}{c}$ 得 $3t^2-7t+3=0$，
    故 $t=\dfrac{7\pm\sqrt{13}}{6}$。$t<1$ 时 $b$ 最大且 $b^2>a^2+c^2$，$B$ 为钝角；
    $t>1$ 时 $c$ 最大且 $c^2>a^2+b^2$，$C$ 为钝角。故 $\triangle ABC$ 为钝角三角形。
  - **(3)** $t+\dfrac1t=\dfrac73$，故 $b+c=a\left(\sqrt t+\dfrac{1}{\sqrt t}\right)=\sqrt{39}$，周长 $=3+\sqrt{39}$。

### 17.（本题满分 15 分）

已知函数 $f(x)=\dfrac{3+ax}{4+x^2}\ (a\in R)$。

(1) 若 $a=1$ 时，求曲线 $y=f(x)$ 在 $(1,f(1))$ 处的切线方程；

(2) 若 $f(x)$ 在 $x=-1$ 时取得极值，

- ① 求 $f(x)$ 的单调区间；
- ② 方程 $f(x)=m$ 有两个根，求 $m$ 的取值范围。

- 参考结论：
  - **(1)** $f(1)=\dfrac45$，$f'(x)=\dfrac{-ax^2-6x+4a}{(4+x^2)^2}$，$f'(1)=-\dfrac{3}{25}$，
    切线 $y-\dfrac45=-\dfrac{3}{25}(x-1)$，即 $3x+25y-23=0$（$y=-\dfrac{3}{25}x+\dfrac{23}{25}$）。
  - **(2)** $f'(-1)=\dfrac{3a+6}{25}=0\Rightarrow a=-2$，此时 $f(x)=\dfrac{3-2x}{4+x^2}$，
    $f'(x)=\dfrac{2(x-4)(x+1)}{(4+x^2)^2}$。
    - **①** 增区间 $(-\infty,-1)$、$(4,+\infty)$；减区间 $(-1,4)$。极大值 $f(-1)=1$，极小值 $f(4)=-\dfrac14$。
    - **②** 结合 $x\to\pm\infty$ 时 $f(x)\to0$，方程有两个根 $\iff m\in\left(-\dfrac14,0\right)\cup(0,1)$。

### 18.（本题满分 17 分）

如图，已知直线 $l_1\parallel l_2$，$l_1,l_2$ 之间的距离为 $2\sqrt{15}$，点 $D,E$ 分别在直线 $l_1,l_2$ 上，
且直线 $DE$ 与 $l_1,l_2$ 夹角为 $\theta$，且 $\cos\theta=\dfrac14$，点 $A$ 为线段 $DE$ 的中点，
$B$ 为直线 $l_1$ 上（$D$ 右侧）的一个动点，作 $AB\perp AC$，使得 $AC$ 与直线 $l_2$ 交于点 $C$。

(1) 若 $BD=2$，求 ① $AB$ 及 $\cos\angle ABD$ 的值；② $S_{\triangle ABC}$；

(2) 设 $\angle ABD=\alpha$，写出 $\triangle ABC$ 面积关于 $\alpha$ 的函数解析式 $f(\alpha)$，并求面积的最小值。

- 参考结论：
  - 关键量：$\sin\theta=\dfrac{\sqrt{15}}{4}$，$|DE|=\dfrac{2\sqrt{15}}{\sin\theta}=8$，$|AD|=4$，
    $DE$ 的水平投影为 $2$，故 $A$ 在 $D$ 左侧水平距离 $1$、竖直高度 $\sqrt{15}$ 处。
  - **(1)①** 取 $D(0,0)$、$B(2,0)$、$A(-1,\sqrt{15})$，$AB=\sqrt{9+15}=2\sqrt6$；
    $\cos\angle ABD=\dfrac{BD^2+AB^2-AD^2}{2\cdot BD\cdot AB}=\dfrac{\sqrt6}{4}$。
  - **(1)②** 直线 $AC$ 与 $l_2:y=2\sqrt{15}$ 交于 $C(4,2\sqrt{15})$，$|AC|=2\sqrt{10}$，
    $S_{\triangle ABC}=\dfrac12\cdot AB\cdot AC=4\sqrt{15}$。
  - **(2)** $AB=\dfrac{\sqrt{15}}{\sin\alpha}$，$AC=\dfrac{\sqrt{15}}{\cos\alpha}$，
    $f(\alpha)=\dfrac12\cdot AB\cdot AC=\dfrac{15}{\sin 2\alpha}$，$\alpha\in\left(0,\arctan\sqrt{15}\right)$；
    $2\alpha=\dfrac{\pi}{2}$ 即 $\alpha=\dfrac{\pi}{4}$ 时取最小值 $15$。

### 19.（本题满分 17 分）

已知函数 $f(x)=3e^x-ax-3$，$a\in R$。

(1) 讨论函数 $f(x)$ 的极值情况；

(2) 若函数 $f(x)$ 有两个零点，求 $a$ 的取值范围；

(3) 若 $a=1$，证明：当 $x>-\dfrac13$ 时，$f(x)\ge2\sin x$。

- 参考结论：
  - $f'(x)=3e^x-a$。
  - **(1)** $a\le0$ 时 $f'(x)>0$，$f(x)$ 在 $R$ 上单调递增，无极值；
    $a>0$ 时 $x<\ln\dfrac a3$ 递减、$x>\ln\dfrac a3$ 递增，在 $x=\ln\dfrac a3$ 处取极小值
    $f\left(\ln\dfrac a3\right)=a-a\ln\dfrac a3-3$，无极大值。
  - **(2)** 需 $a>0$ 且极小值小于 $0$：记 $g(a)=a-a\ln\dfrac a3-3$，$g'(a)=-\ln\dfrac a3$，
    $g(a)$ 在 $a=3$ 处取最大值 $g(3)=0$，故 $g(a)<0\iff a>0$ 且 $a\ne3$，
    即 $a\in(0,3)\cup(3,+\infty)$。
  - **(3)** $a=1$ 时 $f(x)=3e^x-x-3$。令 $h(x)=3e^x-x-3-2\sin x$，
    $h'(x)=3e^x-1-2\cos x$，$h'(0)=0$；$x>0$ 时 $3e^x>3\ge1+2\cos x$ 得 $h'(x)>0$；
    $-\dfrac13<x<0$ 时 $h'(x)<0$。故 $h(x)$ 在 $\left(-\dfrac13,0\right)$ 递减、在 $(0,+\infty)$ 递增，
    $h(x)\ge h(0)=0$，等号在 $x=0$ 处取得。
