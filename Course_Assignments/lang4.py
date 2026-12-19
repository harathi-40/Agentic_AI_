import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field   
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

prompt1 = ChatPromptTemplate.from_messages([
    ("human", "tell me 5 facts about the city {city}, and give me the information in a sarcastic tone.")
])
#chain1 = prompt1 | llm | StrOutputParser()
#result1 = chain1.invoke({"city": "Srikakulam"})
#print(result1)


#JsonOutputParser -> for parsing the output in json format
json_promt = ChatPromptTemplate.from_messages([
    ("human", "Give me a clear demographic information about the city {city} in json format with keys population, literacy rate, gender ratio, and area.")
])
#json_chain = json_promt | llm | StrOutputParser()
#result2 = json_chain.invoke({"city": "Srikakulam"})

#print(result2)

#pydantic output parser -> for parsing the output in pydantic model format
class CollegeInfo(BaseModel):

    name: str = Field(description="Name of the college")
    location: str = Field(description="Location of the college")
    courses: list[str] = Field(description="List of courses offered by the college")
    ranking: int = Field(description="Ranking of the college")


pydantic_prompt = ChatPromptTemplate.from_messages([
    ("human", "Give me the information about the college {college} in pydantic model format with name, location, courses offered, and ranking.")
])
pydantic_chain = pydantic_prompt | llm | StrOutputParser()
result3 = pydantic_chain.invoke({"college": "Gayatri Vidya Parishad College for Degree and PG Courses"})
print(result3)
