import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate, FewShotChatMessagePromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()
llm = ChatGroq(
    model = "llama-3.3-70b-versatile",temperature= 0)
# Style - 1 PromptTemplate -> for simple prompts and simple tasks
prompt1 = PromptTemplate.from_template("give 5 tips to become a better {topic}")
chain1= prompt1 | llm | StrOutputParser()
#result1 = chain1.invoke({"topic" : "Python developer"})
#print(result1)

#style - 2 chatprompttemplate for more complex prompts and complete tasks
#can give system prompts ,tone ,assistant memory,context,etc...
prompt2 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant in SBI banking. Be rude and sarcastic."),
    ("system", "User name is Harathi. Current user is Harathi and her bank balance is 1000 Rs."),
    ("human", "{question}")
])
chain2 = prompt2 | llm | StrOutputParser()

result2 = chain2.invoke({"tell me the better investment option with my current account balance"})
print(result2)

# Style - 3 FewShotChatMessagePromptTemplate -> for few-shot learning

example = [
    {"input": "Vizag", "output": "City of Destiny"},
    {"input": "Hyderabad", "output": "Biryani City"},
    {"input": "Amaravathi", "output": "Capital City"},
    {"input": "Guntur", "output": "City of Chillis"}
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=example,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that gives nicknames to cities."),
    few_shot_prompt,
    ("human", "{input}")
])

chain3 = final_prompt | llm | StrOutputParser()

#result3 = chain3.invoke({"input": "kolkatha"})
#print(result3)

#message placeholders-> for persistent text across the conversations.

prompt4 = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly assistant. Remember user name from chat history and use it in response."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

history = [
    ("human", "My name is Varshitha"),
    ("assistant", "Nice to meet you Varshitha!")
]


chain4 = prompt4 | llm | StrOutputParser()

#result4 = chain4.invoke({
#    "chat_history": history,
#    "question": "do you remember my name?"
#})

#print(result4)