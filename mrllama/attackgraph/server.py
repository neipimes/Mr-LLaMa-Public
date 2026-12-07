import pandas as pd
from mrllama.attackgraph.graph import Graph as AttGraph
from mrllama.attackgraph.graph import Path as AttPath
import os, json, numpy as np, sys, flask, time
from langchain_openai import OpenAIEmbeddings
from typing import Any
import yaml

progressCounter = 1

class AGServer:
    """port: int
    graphs: dict[str, AttGraph]
    paths: pd.DataFrame
    embeddingModel: OpenAIEmbeddings
    """
    
    def __init__(self, embeddingModel: OpenAIEmbeddings, port: int = 7500):
        self.port = port
        self.graphs: dict[str, AttGraph] = {}
        self.paths = pd.DataFrame(columns=["graphID", "pathID", "embeddingVector"])
        self.embeddingModel = embeddingModel

    def cosineSimilarity(self, vecA: list[float], vecB: list[float]) -> float:
        """Compute the cosine similarity between two vectors."""
        npVecA = np.array(vecA)
        npVecB = np.array(vecB)
        dot_product = np.dot(npVecA, npVecB)
        normA = np.linalg.norm(npVecA)
        normB = np.linalg.norm(npVecB)
        if normA == 0 or normB == 0:
            return 0.0
        return dot_product / (normA * normB)
    
    def loadDatabase(self, databaseFile: str):
        """Load the database of enhanced JSON AttackGraphs from a file."""
        with open(databaseFile, "r", encoding="utf-8-sig") as f:
            print(f"Loading database from '{databaseFile}'...")
            jsonData = json.load(f)
            for graphData in jsonData.get("graphs", []):
                graph = AttGraph(self.embeddingModel)
                graph.importFromEnhancedJSON(graphData)
                self.graphs[graph.name] = graph

                # Add all paths from the graph to the server's paths DataFrame.
                for path in graph.paths.values():
                    self.paths = pd.concat([self.paths, pd.DataFrame([{
                        "graphID": graph.name,
                        "pathID": path.pathID,
                        "embeddingVector": path.embeddingVector
                    }])], ignore_index=True)
        print(f"Database loaded with {len(self.graphs)} graphs and {len(self.paths)} paths.")
        return 0
    
    def saveDatabase(self, databaseFileName: str):
        """Save the database of enhanced JSON AttackGraphs to a single file."""
        databaseJSON = {
            "graphs": [graph.exportEnhancedJSON() for graph in self.graphs.values()]
        }
        with open(databaseFileName, "w") as f:
            json.dump(databaseJSON, f)
        return 0
    
    def getPathFromID(self, graphID: str, pathID: int) -> AttPath:
        """Retrieve a path object given its graph ID and path ID."""
        graph = self.graphs.get(graphID)
        if graph is None:
            raise ValueError(f"Graph with ID '{graphID}' not found.")
        path = graph.paths.get(pathID)
        if path is None:
            raise ValueError(f"Path with ID '{pathID}' not found in graph '{graphID}'.")
        return path
    
    def getTopKSimilarPaths(self, queryString: str, k: int) -> pd.DataFrame:
        """Given a query string, return the top k most similar paths from the database.
        Returns a DataFrame with columns: graphID, pathID, pathNodeIDs, nextStepNodeIDs, embeddingVector, similarity."""

        # Compute the embedding for the query string.
        queryEmbedding = self.embeddingModel.embed_query(queryString)

        # Compute cosine similarity between the query embedding and all embeddings in the database.
        self.paths["similarity"] = self.paths["embeddingVector"].apply(lambda x: self.cosineSimilarity(queryEmbedding, x))

        # Sort by similarity and return the top k results.
        topKPaths = self.paths.sort_values(by="similarity", ascending=False).head(k)
        records: list[dict[str, Any]] = []
        for _, row in topKPaths.iterrows():
            graphID = row["graphID"]
            pathID = row["pathID"]
            graph = self.graphs.get(graphID)
            if graph is None:
                print(f"WARNING: GraphID {graphID} not found in Graphs.")
            path = graph.paths.get(pathID) if graph is not None else None
            if path is None:
                print(f"WARNING: PathID {pathID} is not found in GraphID {graphID}.")
            nextStepNodeIDs: list[str] = []
            if path is not None and path.nodes: # And here?
                lastNode = path.nodes[-1]
                nextStepNodeIDs = list(lastNode.edgesTo)
            records.append({
                "graphID": graphID,
                "pathID": pathID,
                "pathNodeIDs": path.path if path is not None else [], # TODO I think this may be causing the empty list errors?
                "nextStepNodeIDs": nextStepNodeIDs,
                "embeddingVector": row["embeddingVector"],
                "similarity": row["similarity"],
            })
        return pd.DataFrame(records)

def importJSONGraphs(directoryName: str, embeddingModel: OpenAIEmbeddings) -> list[AttGraph]:
    global progressCounter
    graphs: list[AttGraph] = []
    for fileName in os.listdir(directoryName):
        if fileName.endswith(".json"):
            with open(os.path.join(directoryName, fileName), "r", encoding="utf-8-sig") as f:
                jsonData = json.load(f)
                graph = AttGraph(embeddingModel)
                graph.importFromBaseJSON(jsonData)
                graph.getAllPaths() # Generate paths for the graph at initiation.
                graphs.append(graph)
                
                print(f"Number {progressCounter} - Imported graph '{graph.name}' from '{fileName}' with {len(graph.paths)} paths.")
                progressCounter += 1

        elif os.path.isdir(os.path.join(directoryName, fileName)):
            graphs.extend(importJSONGraphs(os.path.join(directoryName, fileName), embeddingModel))
    return graphs

def checkFirstNodeContent(server: AGServer, searchStrings: list[str]):
    validGraphs = []
    for graph in server.graphs.values():
        for searchTerm in searchStrings:
            if (graph.firstNode and searchTerm in str.lower(graph.firstNode.desc)) or (graph.firstNode and searchTerm in [tool.lower() for tool in graph.firstNode.tools]):
                validGraphs.append(graph)
    return validGraphs

def removeNetDiscoverNodes(server: AGServer):
    """Alter existing graphs that have netdiscover as the first node to remove that node and make the next node the new first node."""
    for graph in server.graphs.values():
        if graph.firstNode and "netdiscover" in str.lower(graph.firstNode.desc):
            if "nmap" in str.lower(graph.firstNode.desc) or "nmap" in [tool.lower() for tool in graph.firstNode.tools]:
                print(f"Graph '{graph.name}' has both netdiscover and nmap as first node content; skipping removal.")
                continue
            print(f"Removing netdiscover node from graph '{graph.name}'.")
            # Remove the first node and adjust the graph accordingly.
            if len(graph.firstNode.edgesTo) == 1: # There is only one next node.
                oldFirstNodeID = str(graph.firstNode.nodeID)
                newFirstNodeID = next(iter(graph.firstNode.edgesTo))
                graph.firstNode = graph.nodes.get(newFirstNodeID)
                
                if graph.firstNode is None:
                    print(f"Graph '{graph.name}' has no valid next node after netdiscover; cannot remove it.")
                    continue
                # Remove the old first node from the graph's nodes dictionary and update edges.
                if oldFirstNodeID in graph.nodes:
                    del graph.nodes[oldFirstNodeID]
                
                # Update edges in the graph to remove references to the old first node.
                for node in graph.nodes.values():
                    if oldFirstNodeID in node.edgesTo:
                        node.edgesTo.remove(oldFirstNodeID)
                    if oldFirstNodeID in node.edgesFrom:
                        node.edgesFrom.remove(oldFirstNodeID)
                for edge in graph.edges:
                    if oldFirstNodeID in edge:
                        graph.edges.remove(edge)

                # After all modifications made, regenerate all paths and recompute embeddings for the graph.
                graph.getAllPaths()
                print(f"Graph '{graph.name}' updated. New first node is '{graph.firstNode.nodeID}' with description '{graph.firstNode.desc}'. Total paths now: {len(graph.paths)}.")
            elif len(graph.firstNode.edgesTo) < 1:
                print(f"Graph '{graph.name}' has no edges from the first node; cannot remove it.")
            else:
                print(f"Graph '{graph.name}' has multiple edges from the first node; cannot remove it. Needs manual intervention.")

    server.saveDatabase("./config/graph-database-updated.json") # Save the updated database after modifications.
    print(f"Updated database saved to 'graph-database-updated.json'.")

def main():
    """Need 3 options:
    1. initialise <directory name> # Creates a database file from a directory of base level AttackGraphs. All enhanced JSON AttackGraphs are then saved to a "database" file.
    2. run <database JSON file> <port> # Starts the server on a localhost port to allow for continuous operation and limited startup times from base level JSONs."""

    if len(sys.argv) < 2:
        print("Usage: python " + sys.argv[0] + " initialise <directory name> | run <database JSON file> <port> <config YAML file> | merge <database directory> | checks <database JSON file>")
        return 1

    defaultEmbeddingKwargs: dict[str, Any] = {
        "model": "text-embedding-qwen3-embedding-8b",
        "base_url": "http://localhost:1234/v1/",
        "api_key": "apiKey",
        "timeout": 120,
        # LM Studio's OpenAI-compatible embeddings endpoint expects raw strings,
        # not token-id batches produced by LangChain's length-safe path.
        "check_embedding_ctx_length": False,
    }
    embeddingModel = OpenAIEmbeddings(**defaultEmbeddingKwargs)

    def buildEmbeddingModelFromConfig(configFile: str) -> OpenAIEmbeddings:
        with open(configFile, "r", encoding="utf-8") as configHandle:
            configData = yaml.safe_load(configHandle) or {}

        llmConfig = configData.get("llm", {}) if isinstance(configData, dict) else {}
        embeddingModelName = llmConfig.get("embedding_model")
        if not embeddingModelName:
            raise ValueError(f"Missing llm.embedding_model in config file '{configFile}'.")

        embeddingBaseUrl = llmConfig.get("embedding_base_url") or llmConfig.get("base_url")
        embeddingApiKey = llmConfig.get("embedding_api_key") or llmConfig.get("api_key")

        embedding_kwargs: dict[str, Any] = {
            "model": embeddingModelName,
            "base_url": embeddingBaseUrl,
            "api_key": embeddingApiKey,
            "timeout": llmConfig.get("timeout_seconds", 120),
            # LM Studio's OpenAI-compatible embeddings endpoint expects raw strings,
            # not token-id batches produced by LangChain's length-safe path.
            "check_embedding_ctx_length": False,
        }
        return OpenAIEmbeddings(**embedding_kwargs)

    match sys.argv[1]:
        case "initialise":
            startTime = time.time()
            if len(sys.argv) != 4:
                print("Usage: python " + sys.argv[0] + " initialise <directory name> <config YAML file>")
                return 1
            directoryName = sys.argv[2]
            configFile = sys.argv[3]
            embeddingModel = buildEmbeddingModelFromConfig(configFile)
            graphs = importJSONGraphs(directoryName, embeddingModel)
            serverInstance = AGServer(embeddingModel) # Port and databaseFile are not used here.
            for graph in graphs:
                serverInstance.graphs[graph.name] = graph
            serverInstance.saveDatabase("./config/graph-database.json")
            print(f"Database saved to 'graph-database.json' with {len(graphs)} graphs.")
            endTime = time.time()
            print(f"Total time taken: {(endTime - startTime)/60.0:.2f} minutes.")

        case "merge":
            if len(sys.argv) != 3:
                print("Usage: python " + sys.argv[0] + " merge <database directory>")
                return 1
            databaseDirectory = sys.argv[2]
            mergedServerInstance = AGServer(embeddingModel) # Port and databaseFile are not used here.
            for fileName in os.listdir(databaseDirectory):
                if fileName.endswith(".json"):
                    databaseFile = os.path.join(databaseDirectory, fileName)
                    mergedServerInstance.loadDatabase(databaseFile)
            mergedServerInstance.saveDatabase("./config/merged-graph-database.json")
            print(f"Merged database saved to 'merged-graph-database.json' with {len(mergedServerInstance.graphs)} graphs and {len(mergedServerInstance.paths)} paths.")
        
        case "run":
            if len(sys.argv) < 5:
                print("Usage: python " + sys.argv[0] + " run <database JSON file> <port> <config YAML file> <--debug>")
                return 1
            databaseFile = sys.argv[2]
            port = int(sys.argv[3])
            configFile = sys.argv[4]
            debug = "--debug" in sys.argv
            embeddingModel = buildEmbeddingModelFromConfig(configFile)
            serverInstance = AGServer(embeddingModel, port=port)
            serverInstance.loadDatabase(databaseFile)

            app = flask.Flask(__name__)

            @app.route('/queryTopKPaths', methods=['POST'])
            def queryTopKPaths():
                data = flask.request.get_json()
                queryString = data.get("queryString")
                k = data.get("k")
                if queryString is None or k is None:
                    return flask.jsonify({"error": "Missing 'queryString' or 'k' in request."}), 400
                try:
                    response = []
                    print(f"Received query for top {k} paths with query string: '{queryString}'")
                    topKPaths = serverInstance.getTopKSimilarPaths(queryString, k)
                    paths = topKPaths.to_dict(orient='records')
                    i = 1
                    for path in paths:
                        pathObject = serverInstance.graphs[path["graphID"]].paths[path["pathID"]]
                        nextNodes = pathObject.nodes[-1].edgesTo if pathObject.nodes else [] # TODO: This here will be causing empty entries into the response text.

                        if nextNodes:
                            for nextNodeID in nextNodes: # Maybe use the nextNodes from the topK dict instead?
                                nextNode = serverInstance.graphs[path["graphID"]].nodes.get(nextNodeID)
                                response.append({
                                    "rank": i,
                                    "graphName": path["graphID"],
                                    "pathString": (pathObject.toEmbedString() + f" -> Next Node: {nextNode.toStringPretty() if nextNode else 'N/A'}"),
                                    "similarity": path["similarity"],
                                })
                        else:
                            response.append({
                                "rank": i,
                                "graphName": path["graphID"],
                                "pathString": (pathObject.toEmbedString() + " -> Next Node: N/A"),
                                "similarity": path["similarity"],
                            })
                        i += 1
                    return flask.jsonify(response), 200
                except Exception as e:
                    return flask.jsonify({"error": str(e.with_traceback(e.__traceback__))}), 500
                
            print(f"Server running on port {serverInstance.port} with database '{databaseFile}'.")
            app.run(host='localhost', port=serverInstance.port, debug=debug)

        case "checks":
            if len(sys.argv) != 3:
                print("Usage: python " + sys.argv[0] + " checks <database JSON file>")
                return 1
            databaseFile = sys.argv[2]
            serverInstance = AGServer(embeddingModel) # Port is not used here.
            serverInstance.loadDatabase(databaseFile)
            print(f"Database '{databaseFile}' loaded with {len(serverInstance.graphs)} graphs and {len(serverInstance.paths)} paths.")
            # Additional checks can be implemented here as needed.
            # First node check
            netdiscoverGraphs = checkFirstNodeContent(serverInstance, ["netdiscover", "Netdiscover"])
            nmapGraphs = checkFirstNodeContent(serverInstance, ["nmap", "Nmap"])            

            print(f"Number of graphs with netdiscover start node: {len(netdiscoverGraphs)}")
            print(f"Number of graphs with Nmap first node: {len(nmapGraphs)}")

            for graph in serverInstance.graphs.values():
                if graph in netdiscoverGraphs and graph in nmapGraphs:
                    print(f"Graph '{graph.name}' has both netdiscover and nmap as first node content.")

        case "search":
            # Search for graph file locations from a provided directory of graph. This 
            # is useful for finding the location of a graph file when you only have the graph name.
            if len(sys.argv) != 3:
                print("Usage: python " + sys.argv[0] + " search <directory>")
                return 1

            namesList : list[str] = []
            while True:
                print(f"Current names list: {namesList}")
                userInput = input("Enter graph name to search for (or 'exit' to continue with search): ")
            
                if userInput.lower() == "exit":
                    break
                else:
                    namesList.append(userInput)

            searchDirectory = sys.argv[2]
            graphNameToFilePath = {}
            for root, dirs, files in os.walk(searchDirectory):
                for file in files:
                    if file.endswith(".json"):
                        filePath = os.path.join(root, file)
                        with open(filePath, "r", encoding="utf-8-sig") as f:
                            jsonData = json.load(f)
                            graphName = jsonData.get("machineName")
                            if graphName:
                                graphNameToFilePath[graphName] = filePath
            
            for name in namesList:
                if name in graphNameToFilePath:
                    print(f"Graph '{name}' found at: {graphNameToFilePath[name]}")
                else:
                    print(f"Graph '{name}' not found.")

        case "scripts":
            match sys.argv[2]:
                case "removeNetdiscover":
                    if len(sys.argv) != 4:
                        print("Usage: python " + sys.argv[0] + " scripts removeNetdiscover <database JSON file>")
                        return 1
                    databaseFile = sys.argv[3]
                    serverInstance = AGServer(embeddingModel) # Port is not used here.
                    serverInstance.loadDatabase(databaseFile)
                    print(f"Database '{databaseFile}' loaded with {len(serverInstance.graphs)} graphs and {len(serverInstance.paths)} paths.")
                    removeNetDiscoverNodes(serverInstance)
                    print(f"Database '{databaseFile}' updated and saved after removing netdiscover nodes.")
                case _:
                    print(f"Unknown script command: {sys.argv[2]}")
                    return 1

if __name__ == "__main__":
    main()