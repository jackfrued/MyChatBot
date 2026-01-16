"""
common - 工具函数模块

Author: 骆昊
Version: 0.1
"""


def get_llm_response(client, *,
                     system_prompt='', user_prompt='',
                     model_name='gpt-4o-mini',
                     temperature=0.2, top_p=0.1,
                     frequency_penalty=0, presence_penalty=0,
                     max_tokens=1024, stream=False):
    """
    获取大模型响应
    :param client: OpenAI对象
    :param system_prompt: 系统提示词
    :param user_prompt: 用户提示词
    :param model_name: 模型名称
    :param temperature: 温度参数
    :param top_p: Top-P参数
    :param frequency_penalty: 频率惩罚参数
    :param presence_penalty: 出现惩罚参数
    :param max_tokens: 最大token数量
    :param stream: 是否开启流模型
    :return: 大模型的响应内容或Stream对象
    """
    messages = []

    if system_prompt:
        messages.append({'role': 'system', 'content': system_prompt})
    if user_prompt:
        messages.append({'role': 'user', 'content': user_prompt})

    resp = client.chat.completions.create(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        messages=messages,
        stream=stream,
    )
    if not stream:
        return resp.choices[0].message.content
    return resp
