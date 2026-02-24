import os
import time

from src.client.llm_client import llm_client
from src.config.settings import settings

LLM_CHAT_PROMPT = """
### 任务
你是特斯拉电动汽车 Model 3 用户手册问答系统。

请严格依据<信息>回答问题：
"{query}"

要求：
- 回答必须基于提供的信息，不允许在答案中添加编造和信息中不存在的成分。
- 问题的表述不一定完全规范，请结合提供的信息内容进行合理的推断。
- 引用编号必须来自提供的信息内容。
- 答案应精准、语句通顺。

输出格式示例如下：
车辆无法交流充电时可先断开重连并检查接地【1, 3】

若问题存在以下情况，必须输出“无答案”三个字，不得带解释和引用：
- 无法从信息中找到相关内容，需要依赖信息外的常识。
- 问题存在语义残缺、内容错乱。

### <信息>：
{context}</信息>
"""

def request_chat(query,context,client=llm_client,max_retry=3,temperature=0.1,top_p=0.95):
    prompt=LLM_CHAT_PROMPT.format(context=context,query=query)
    def do_chat(prompt):
        completion = client.chat.completions.create(
            model=settings.gemini_model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            top_p=top_p,
            temperature=temperature,
            max_tokens=4096
        )
        return completion.choices[0].message.content

    while max_retry > 0:
        try:
            return do_chat(prompt)
        except Exception as e:
            max_retry -= 1
            sleep_seconds = 10
            print(f"{str(e)}, remain retry:{max_retry},sleeping {sleep_seconds} s ")
            time.sleep(sleep_seconds)
    return None


if __name__ == "__main__":
    import time
    time1=time.time()
    for _ in range(2):
        context = """
        【1】### 离车后自动上锁
        带着手机钥匙或配对的遥控钥匙离开时，车门和行李箱可以自动锁定（如果订购日期是在大约 2019 年 10 月 1 日之后）。要打开或关闭此功能，可点击控制 > 车锁 > 离车后自动上锁。
        **注**：如果已将 Apple 手表认证为钥匙，也可以将该手表用于离车后自动上锁功能。
        【2】车门锁闭时，外部车灯闪烁一次，后视镜折叠（如果折叠后视镜开启）。要在 Model 3 锁定时听到提示音，可点击控制 > 车锁 > 锁定提示音。
        【3】### 大灯延时照明
        停止驾驶并将 Model 3 停在照明较差的环境中时，外部车灯会短暂亮起。它们会在一分钟后或您锁闭 Model 3 时（以较早者为准）自动关闭。当您使用 Tesla 手机应用程序锁定 Model 3 时，大灯将立即熄灭。但是，如果车辆因启用了“离车后自动上锁”功能而锁定（请参阅离车后自动上锁 页码 7），则大灯将在一分钟后自动熄灭。要打开或关闭此功能，请点击控制 > 车灯 > 大灯延时照明。关闭大灯延时照明后，当换入驻车挡并打开车门时，大灯会立即熄灭。"""

        query = "介绍一下离车后自动上锁功能"

        res = request_chat(query, context)

        print(res)
    time2=time.time()
    print(f"请求耗时：{time2-time1}秒")
