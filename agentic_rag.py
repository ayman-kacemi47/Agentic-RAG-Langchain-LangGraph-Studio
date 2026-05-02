from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv.ipython import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)

@tool
def get_employee_info(name: str):
    """
    Get information about a give employee (name, salary, seniority)
    """
    print("get_employee_info invoked")

    return {"name":name, "salary":12000, "seniority":4}

@tool
def send_mail(mail: str, subject: str, content:str):
    """
    Send email with content and subject
    """
    print(f"Sending mail to {mail}, subject: {subject}, content: {content}")
    return f"email successfully sent to {mail}, subject: {subject}, content: {content}"


embedding_model= OpenAIEmbeddings()

chunks = [
    "Je m'appelle Ayman Kacemi, j'ai 24 ans et je suis ingénieur logiciel et développeur full-stack.",
    "Je poursuis actuellement un Master en Ingénierie Informatique, spécialité Big Data et Cloud Computing à l'ENSET Mohammedia.",
    "J'ai obtenu ma Licence en Sciences Mathématiques et Informatiques à la FSBM de Casablanca en juillet 2023.",
    "Techniquement, je suis passionné par l'architecture système, les microservices, et des technologies comme Spring Boot, Angular, React.js et Next.js.",
    "En dehors du développement, je suis très actif dans le domaine du fitness et de la musculation, avec pour objectif d'améliorer ma composition corporelle.",
    "J'aime beaucoup jouer au billard anglais (blackball), et je m'intéresse particulièrement aux stratégies de jeu et aux techniques de tir.",
    "Côté cinéma, j'apprécie les films d'action, de mystère et les thrillers, de préférence en version originale.",
    "J'écoute régulièrement de la musique francophone (du rap français, ou des artistes comme Aznavour, Slimane et Claudio Capéo) pour perfectionner mon français.",
    "Actuellement, je travaille sur cvTech, un projet de plateforme de recrutement basée sur l'IA, en parallèle de mon stage de fin d'études chez BI-NEWVISION."
]

vector_store = Chroma.from_texts(
    texts=chunks,
    collection_name="cv_infos",
    embedding=embedding_model
)

retriever = vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever, name="cv_tool",
    description= "Get information about me"
)

llm = ChatOpenAI(model = "gpt-4o", temperature=0)
agent = create_agent(
    model=llm,
    tools=[send_mail, get_employee_info, retriever_tool],
    system_prompt="Answer the user query using provided"
)

resp  = agent.invoke(input={"messages":[HumanMessage("C'est quoi le salaire de Yassine")]})

print(resp["messages"][-1].content)
