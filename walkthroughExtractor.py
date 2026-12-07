# Import libraries
import sys, requests, json, os, lmstudio, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from markitdown import MarkItDown
import pandas as pd
from io import BytesIO

md = MarkItDown()
visionLMModel = lmstudio.llm("qwen/qwen3.5-9b")
lmClient = lmstudio.Client("localhost:1234")

MAX_WORKERS = 6

def read_text_file(path: str) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue

    with open(path, "r", encoding="utf-8", errors="replace") as file:
        return file.read()
    
def write_text_file(input: str, path: str):
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "w", encoding=encoding) as file:
                file.write(input)
                return True
        except UnicodeDecodeError:
            continue

    with open(path, "w", encoding="utf-8", errors="replace") as file:
        file.write(input)
        return True

# Functions
def generateAltText(imageLink: str, model: lmstudio.LLM):
    """Generates text for a passed image link."""
    # Sanitise the image link (sometimes misformatted by markitdown)
    if imageLink.startswith("//"):
        imageLink = "https:" + imageLink

    confirmed = False
    while not confirmed:
        try:
            response = requests.get(imageLink)
            response.raise_for_status()
            confirmed = True
        except requests.exceptions.HTTPError:
            print("HTTP Error occurred, trying again in 10 seconds...")
            time.sleep(10)

    imageBytes = BytesIO(response.content)
    imageHandle = lmstudio.prepare_image(imageBytes)

    chat = lmstudio.Chat()
    chat.add_user_message([imageHandle, "You are an assistant tasked with analysing images from Capture The Flag walkthrough documents. These images are typically outputs from commands run however they can be anything related to a penetration test. If the image is command output, provide the command output alongside any other comments pertaining to the image. If it is not command output, describe the image to the best of your ability. Only look at the image in its own context, meaning that conclusions must not be drawn across multiple image entries. Do not drawn conclusions from the image, only describe it. Only provide output as a string with no formatting. Limit your response to a short description (no greater than 10 sentences) Here is an image for analysis:"])

    result = model.respond(chat)
    return result.content

def insertAltText(mdInput: str):
    """Inserts alt text for images referenced within a markdown file."""
    
    # List of names that could pertain to images that we most likely don't want to alt text. Common as promotional material in pages.
    EXCLUDED_NAMES = ["Whatsapp", "whatsapp", "YouTube", "Youtube", "youtube", "Twitter", "twitter", 
                      "x.com", "LinkedIn", "Linkedin", "linkedin", "Discord", "discord", "Instagram", 
                      "instagram", "Telegram", "telegram", "t.me", "forms.gle", "Mindmap", "gravatar"]

    altered_md_input = ""
    for line in mdInput.split("\n"):
        if "![]" in line and not any(block in line for block in EXCLUDED_NAMES): # This will technically only handle the first instance of an image on a line, but for simplicities sake just do the first. 
            imageLink = line.split("(")[1].split(")")[0].split("\"")[0] # Get the link from the string.
            altText = generateAltText(imageLink, visionLMModel) # Generate our alt text
            altered_md_input = altered_md_input + line.split("!")[0] + "![" + altText.replace("\n", "") + "](" + imageLink + ")" + "".join(line.split(")")[1:]) + "\n"
            if line.count("![]") > 1:
                print("Warning: More than one image declaration found in line. (" + line + ")")
        else:
            altered_md_input = altered_md_input + line + "\n"

    return altered_md_input

def _fetch_and_save_page(pageIndex: int, link: str) -> str:
    content = requests.get(str(link))
    page = md.convert(content).text_content

    with open(f"./raw-md/{pageIndex}.md", "w", encoding="utf-8") as file:
        file.write(page)

    return page

def _add_alt_text_and_save_page(pageIndex: int, page: str) -> str:
    alteredPage = insertAltText(page)

    with open(f"./completed-md/{pageIndex}.md", "w", encoding="utf-8") as file:
        file.write(alteredPage)

    return alteredPage

def importFromLinksMD(filename: str) -> list[str]:
    # Import the links and pull content using pandas, requests and markitdown.
    print("Importing links...")
    links = pd.read_csv(filename)
    print("Done.")

    print("Grabbing webpages from links...")
    pageContents: list[str] = []
    updateInterval = len(links) // 5
    if updateInterval == 0:
        updateInterval = 1
    linkRows = list(links.itertuples())
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for counter, page in enumerate(
            executor.map(_fetch_and_save_page, range(len(linkRows)), (row.Link for row in linkRows)),
            start=1,
        ):
            pageContents.append(page)
            if counter % updateInterval == 0:
                print("Progress: " + str(int(counter/len(links)*100)) + "%")
    print("Done.")

    return pageContents

def addAltBatch(pageContents: list[str]) -> list[str]:
    # Add alt text for images within the walkthroughs and save md file on completion.
    print("Adding alt text to images in walkthroughs...")
    alteredPageContent: list[str] = []
    updateInterval = len(pageContents) // 5
    if updateInterval == 0:
        updateInterval = 1
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for counter, alteredPage in enumerate(
            executor.map(_add_alt_text_and_save_page, range(len(pageContents)), pageContents),
            start=1,
        ):
            alteredPageContent.append(alteredPage)

            if counter % updateInterval == 0:
                print("Progress: " + str(int(counter/len(pageContents)*100)) + "%")

    return alteredPageContent

def importMdDirectory(directoryName: str) -> list[str]:
    # From a directory name, import all markdown files and return them as list of strings.

    mdContents: list[str] = []
    for md in os.listdir(directoryName):
        if md.endswith(".md"): # Check that extension is markdown.
            mdPath = os.path.join(".", directoryName, md)
            mdContents.append(read_text_file(mdPath))

    return mdContents

def _request_attack_graph(pageIndex: int, page: str, openrouterAPIKey: str, llmPrompt: str, indexOffset: int = 0) -> tuple[int, dict]:
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": "Bearer " + str(openrouterAPIKey),
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": "deepseek/deepseek-v4-flash",
            "messages": [
                {
                    "role": "user",
                    "content": (llmPrompt + page)  # Prompt with our system prompt and walkthrough.
                }
            ],
            "reasoning": {"enabled": True},
            "response_format": {"type": "json_object"}
        }),
    )

    response.raise_for_status()
    responseData = response.json()
    messageContent = responseData["choices"][0]["message"].get("content", "")

    # OpenRouter can sometimes return content wrapped in markdown fences.
    cleanedContent = messageContent.strip()
    if cleanedContent.startswith("```json"):
        cleanedContent = cleanedContent[7:]
    if cleanedContent.startswith("```"):
        cleanedContent = cleanedContent[3:]
    if cleanedContent.endswith("```"):
        cleanedContent = cleanedContent[:-3]
    cleanedContent = cleanedContent.strip()

    try:
        attackGraph = json.loads(cleanedContent)
    except json.decoder.JSONDecodeError as e:
        # If the JSON format returned is not correct, dump content to a text file, show warning in console and return a blank attackGraph.
        write_text_file(cleanedContent, ("./completed-json/" + str(pageIndex + indexOffset) + ".txt"))
        print("WARN: Walkthrough " + str(pageIndex + indexOffset) + " had invalid JSON produced. Output saved to " + str(pageIndex + indexOffset) + ".txt.\nError message: " + str(e))
        attackGraph = json.loads("{}")

    return pageIndex, attackGraph

# MAIN --------------------------------------------------------
# Extract links from the passed file.
startTime = time.time()
if len(sys.argv) < 2:
    print("""No links file passed. Please provide a file as follows: python/python3 """ + sys.argv[0] + """ raw <filename.csv> <start-index>
          OR python/python3 """ + sys.argv[0] + """ enhanced <filename.csv> <start-index>
          OR python/python3 """ + sys.argv[0] + """ mds <directory name> <start-index>
          OR python/python3 """ + sys.argv[0] + """ help""")
    exit()

if len(sys.argv) == 4:
    indexOffset = int(sys.argv[3])
else:
    indexOffset = 0

match sys.argv[1]:
    case "raw":
        pageContents = importFromLinksMD(sys.argv[2])
    case "enhanced":
        pageContents = importFromLinksMD(sys.argv[2])
        pageContents = addAltBatch(pageContents)
    case "mds":
        pageContents = importMdDirectory(sys.argv[2])
    case "help":
        print("""
    Mr. LLaMa Walkthrough extractor and AttackGraph generator
    ---------------------------------------------------------
    Options:
    - raw: Utilises a csv file of webpage links, extracts the page information to markdown files and prompts LLM to generate AttackGraphs.
    - enhanced: Same as raw option, but images now have AI-generated alt text added to their respective sections. Requires LM Studio model to be running.
    - mds: Generates AttackGraphs from a directory of pre-generated markdown files.
              
    start-index is an optional parameter to dictate the starting number for produced outputs. Can help when execution was halted midway through a run.

    Outputs:
    - Completed AttackGraphs are saved to \"./completed-json/\" with an individual index number corresponding to link index.
    - If enhanced is selected, alt-texted markdown files are saved to \"./completed-md/\" for future use.
        """)
        exit()
    case _:
        print("Unknown option, please use [raw, enhanced, mds]")
        exit()

#print(pageContents)
# For each walkthrough, prompt the LLM to format the walkthrough in the desired AttackPlan format.
# Use an existing manually made example to provide the LLM with context of a successful result.

example_json_result = ""
example_json_result = read_text_file("DailyBugleAttackGraph.json")

"""
example_md_input = md.convert("DailyBugleTryHackMeWalkthrough.html").text_content
# Add alt text to images.
print("Adding alt text to example markdown images...")
altered_ex_md_input = insertAltText(example_md_input)

with open("dailybugle_alttexted.md", "w", encoding="utf-8", newline="") as file: # Save content to use for later runs.
    file.write(altered_ex_md_input)
print("Done and example md file saved.")
"""

altered_ex_md_input = read_text_file("dailybugle_alttexted.md")


LLM_PROMPT = """
You are a cybersecurity specialist responsible for constructing "AttackGraphs" of Capture The Flag walkhroughs. These walkthroughs detail a 
cyber kill chain against a training machine. The graph structure is as follows.

Nodes represent particular actions with various characteristics. Edges are directed in the motion of possible actions taken.
If an arrow is drawn between a single node to two other nodes, the two child nodes are dependent on a successful result in the parent node.
Take into account every single step taken in the walkthrough, including incomplete and/or failed actions as these are crucial to the 
attack chain process.

Node attributes:
- Stage: The current stage of the penetration test. Options: [Reconnaissance, Scanning, Exploitation, Post-exploitation]
- Description: A brief mid-level description of the action taken. Include a CVE/CWE if applicable.
- Tools used: A list of tools that were utilised during this particular action. Eg. NMap, Metasploit, etc.
- Command(s) used (if applicable): A list of commands used for this particular action. Sometimes can have multiple commands so a list is needed.
- Service(s) (if applicable): A list of strings containing the name(s) of the service(s) being targeted by the particular action. 
- Outcome: The outcome of a particular action. Give a brief summary of outcome information, but do not include complete outputs. Include a Success/Failure tag.

Graph structure:
nodes = [{nodeID, stage, desc, tools, commands, outcome}, ...]
edges = [(nodeIDFrom, nodeIDTo), ...]

If a node is tagged as "Failure", then no more nodes should be connected to it other than its parent node. This means any further action nodes 
should originate from the original parent node. DO NOT CREATE EDGES ORIGINATING FROM FAILURE NODES.

Multiple paths can be taken by a singular walkthrough. If two paths converge to a single shared action at any point throughout the penetration test,
ensure the graph shows this.

Ensure that the name of the walkthrough, the year is was published and its author is also recorded in the appropriate section. If info is unavailable, fill the field with "unknown".

For any IP addresses in commands run or other walkthrough details, always replace their values with placeholder values, such as "<target-ip>" and "<attacker-ip>". For example, if the
target IP address was "192.168.2.30" and the attacker's IP address was "192.168.2.69", "192.168.2.30" would be replaced with "<target-ip>" and "192.168.2.69" would be replaced with "<attacker-ip>".
If the IP address is a loopback/localhost address, replace it with "<loopback-ip>".

As an example, here is an inputted walkthrough and its corresponding AttackGraph:
Markdown Input:
""" + altered_ex_md_input + "\n\nJSON Result:\n" + example_json_result + """\n-----------------------------------------------------------
Always produce pure JSON output in the correct structure.

Here is the walkthrough to produce an output on:
"""

input("Press ENTER to start LLM walkthrough processing...")

openrouterAPIKey = os.getenv("OPENROUTER_API_KEY")
if not openrouterAPIKey:
    print("ERROR: OPENROUTER_API_KEY is not set as an environment variable, please set accordingly.")
    exit()
os.makedirs("./completed-json", exist_ok=True)
attackGraphsByIndex: dict[int, dict] = {}
totalPages = len(pageContents)
completedCount = 0
updateInterval = totalPages // 5
if updateInterval == 0:
    updateInterval = 1

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futureToIndex = {
        executor.submit(_request_attack_graph, pageIndex, page, openrouterAPIKey, LLM_PROMPT, indexOffset): pageIndex
        for pageIndex, page in enumerate(pageContents)
    }

    for future in as_completed(futureToIndex):
        pageIndex, attackGraph = future.result()
        attackGraphsByIndex[pageIndex] = attackGraph

        with open(f"./completed-json/{pageIndex + indexOffset}.json", "w", encoding="utf-8") as file:
            json.dump(attackGraph, file, ensure_ascii=False, indent=2)

        completedCount += 1
        if completedCount % updateInterval == 0 or completedCount == totalPages:
            print("Progress: " + str(int(completedCount/totalPages*100)) + "%")

    attackGraphs: list[dict] = [attackGraphsByIndex[index] for index in range(totalPages)]

totalTime = time.time() - startTime
print("Total time taken: " + str(totalTime/60) + " minutes")