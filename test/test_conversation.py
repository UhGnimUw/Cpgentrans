"""
三种对话情景测试脚本
- generate: 单轮模板，检索RAG参考诗句
- translate: 单轮模板，不用RAG
- normal: 多轮对话，使用历史记录
"""
import requests
import json
import time
from datetime import datetime

AGENT_API_URL = "http://localhost:5000"
LOG_DIR = "test/logs"
TIMEOUT = 120


# 测试提示词列表
TEST_PROMPTS = {
    "generate": [
        "请根据'春风又绿江南岸，明月何时照我还'这句诗的意境，创作一首七言绝句",
        "描写秋天枫叶飘落、夕阳西下的景色",
        "请根据'独在异乡为异客，每逢佳节倍思亲'的意境，创作一首表达思乡之情的古诗",
        "描写春天的西湖美景，烟雨蒙蒙，杨柳依依",
        "请根据'会当凌绝顶，一览众山小'的意境，创作一首登山励志的诗",
    ],
    "translate": [
        "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
        "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
        "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
        "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",
        "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。",
    ],
    "normal": [
        "什么是古诗中的比兴手法？",
        "能举例说明吗？",
        "还有其他的修辞手法吗？",
        "请再详细说说夸张手法",
        "古诗中常用哪些意象？",
    ],
}


def log_result(mode, prompt, response, duration, session_id=""):
    """记录测试结果到日志"""
    import os
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, f"test_{datetime.now().strftime('%Y%m%d')}.json")
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "session_id": session_id,
        "prompt": prompt,
        "response": response,
        "duration_seconds": duration,
    }
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def test_single_chat(mode, prompt, session_id=""):
    """测试单次对话"""
    start_time = time.time()
    try:
        resp = requests.post(
            f"{AGENT_API_URL}/api/chat",
            json={"query": prompt, "session_id": session_id, "new_chat": True, "mode": mode},
            timeout=TIMEOUT
        )
        resp.raise_for_status()
        result = resp.json()
        duration = time.time() - start_time

        print(f"  [OK] {mode} | {duration:.1f}s | {result.get('response', '')[:60]}...")
        log_result(mode, prompt, result.get("response", ""), duration, result.get("session_id", ""))
        return result.get("session_id", ""), True
    except Exception as e:
        duration = time.time() - start_time
        print(f"  [FAIL] {mode} | {duration:.1f}s | {e}")
        log_result(mode, prompt, f"ERROR: {e}", duration, session_id)
        return session_id, False


def test_generate_mode(loops=3):
    """测试 generate 模式 (RAG检索)"""
    print(f"\n{'='*60}")
    print("测试模式: generate (RAG检索创作)")
    print(f"循环次数: {loops}")
    print(f"提示词数量: {len(TEST_PROMPTS['generate'])}")
    print(f"总测试次数: {loops * len(TEST_PROMPTS['generate'])}")
    print('='*60)

    success = 0
    for loop in range(loops):
        print(f"\n--- 第 {loop+1}/{loops} 轮 ---")
        for i, prompt in enumerate(TEST_PROMPTS["generate"]):
            _, ok = test_single_chat("generate", prompt)
            if ok:
                success += 1
            time.sleep(0.5)
    return success


def test_translate_mode(loops=3):
    """测试 translate 模式 (翻译)"""
    print(f"\n{'='*60}")
    print("测试模式: translate (古诗翻译)")
    print(f"循环次数: {loops}")
    print(f"提示词数量: {len(TEST_PROMPTS['translate'])}")
    print(f"总测试次数: {loops * len(TEST_PROMPTS['translate'])}")
    print('='*60)

    success = 0
    for loop in range(loops):
        print(f"\n--- 第 {loop+1}/{loops} 轮 ---")
        for i, prompt in enumerate(TEST_PROMPTS["translate"]):
            _, ok = test_single_chat("translate", prompt)
            if ok:
                success += 1
            time.sleep(0.5)
    return success


def test_normal_mode(loops=3):
    """测试 normal 模式 (多轮对话)"""
    print(f"\n{'='*60}")
    print("测试模式: normal (多轮对话)")
    print(f"循环次数: {loops}")
    print(f"提示词数量: {len(TEST_PROMPTS['normal'])}")
    print(f"总测试次数: {loops * len(TEST_PROMPTS['normal'])}")
    print('='*60)

    session_id = ""
    success = 0
    for loop in range(loops):
        print(f"\n--- 第 {loop+1}/{loops} 轮 ---")
        for i, prompt in enumerate(TEST_PROMPTS["normal"]):
            session_id, ok = test_single_chat("normal", prompt, session_id)
            if ok:
                success += 1
            time.sleep(0.5)
        # 每轮结束后创建新session
        _, _ = test_single_chat("normal", "结束对话", session_id)
    return success


def test_all(loops=3):
    """运行所有测试"""
    print(f"\n{'#'*60}")
    print(f"# 古诗智能问答系统 - 三种模式测试")
    print(f"# 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"# 循环次数: {loops}")
    print(f"{'#'*60}")

    # 检查服务是否可用
    try:
        resp = requests.get(f"{AGENT_API_URL}/health", timeout=5)
        print(f"Agent服务状态: {resp.json()}\n")
    except Exception as e:
        print(f"警告: 无法连接Agent服务 ({AGENT_API_URL}): {e}")
        print("继续执行测试...\n")

    total_start = time.time()

    # 依次测试三种模式
    results = {}
    results["generate"] = test_generate_mode(loops)
    results["translate"] = test_translate_mode(loops)
    results["normal"] = test_normal_mode(loops)

    total_duration = time.time() - total_start
    total_tests = sum(len(v) * loops for v in TEST_PROMPTS.values())
    total_success = sum(results.values())

    print(f"\n{'#'*60}")
    print(f"# 测试完成!")
    print(f"# 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"# 总耗时: {total_duration:.1f}秒")
    print(f"# 测试结果:")
    for mode, count in results.items():
        label = {"generate": "RAG创作", "translate": "翻译", "normal": "多轮对话"}[mode]
        print(f"#   {mode:10s} ({label}): {count}/{loops * len(TEST_PROMPTS[mode])} 成功")
    print(f"#   总计: {total_success}/{total_tests} 成功 ({100*total_success/total_tests:.1f}%)")
    print(f"{'#'*60}")


if __name__ == "__main__":
    import sys
    loops = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    test_all(loops=loops)
