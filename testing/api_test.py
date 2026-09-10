from openai import OpenAI

client = OpenAI(
    base_url="https://api.ordbogen.ai/v1",
    api_key="",
)

response = client.responses.create(
    model="odin-2", input="Can you speak danish"
)

print(response)

conversation = client.conversations.create(
  items=[
    {
      "role": "user",
      "content": "Hej, snakker du dansk?"
    }
  ],
  metadata={"topic": "example"},
)

print(conversation)