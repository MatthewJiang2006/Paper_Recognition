"""公式中的对齐环境是排版；真实数字或结构错误仍须计入。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_gold import score_pair

def test_aligned_layout_is_not_content_error():
    assert score_pair(r'$3a^2=a^2+c^2-b^2$',r'$\begin{aligned}&3a^2=a^2+c^2-b^2\\\end{aligned}$')['cer']==0

def test_aligned_number_error_still_counts():
    assert score_pair(r'$=5.5+9.75$',r'$\begin{aligned}&=5.5+9.25\end{aligned}$')['cer']>0
