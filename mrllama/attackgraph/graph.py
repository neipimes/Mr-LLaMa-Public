from langchain_openai import OpenAIEmbeddings
from concurrent.futures import ThreadPoolExecutor

class Node:
    """Class for representing a node in the attack graph, including all important step information."""
    def __init__(self, nodeID, stage, desc, tools, services, commands, outcome, outcomeSuccess = None, finalNode = False):
        self.nodeID: str
        self.stage: str
        self.desc: str
        self.tools: list[str]
        self.services: list[str]
        self.commands: list[str]
        self.outcome: str
        self.outcomeSuccess: bool
        self.edgesFrom: list[str] # List of nodeIDs that have directed edges to this node.
        self.edgesTo: list[str] # List of nodeIDs that this node has directed edges to.
        self.finalNode: bool = False # True if this node is the final node in an Attack (e.g. root flag read).
        
        self.nodeID = nodeID
        self.stage = stage
        self.desc = desc
        self.tools = tools
        self.services = services
        self.commands = commands
        self.outcome = outcome
        self.edgesTo = []
        self.edgesFrom = []
        self.finalNode = finalNode

        if outcomeSuccess is None:
            if "Success" in self.outcome or "success" in self.outcome:
                self.outcomeSuccess = True
            elif "Failure" in self.outcome or "failure" in self.outcome:
                self.outcomeSuccess = False
            else:
                raise ValueError("NodeID: " + str(self.nodeID) + ", Outcome must contain either 'Success' or 'Failure' to determine outcomeSuccess.")
            
    def addEdgeFrom(self, nodeID):
        self.edgesFrom.append(nodeID)

    def addEdgeTo(self, nodeID):
        self.edgesTo.append(nodeID)

    def toStringPretty(self) -> str:
        return f"""
Node ID: {self.nodeID}
Stage: {self.stage}
Description: {self.desc}
Tools used: {self.tools}
Commands used: {self.commands}
Services targeted: {self.services}
Outcome: {self.outcome}
""" # Commands is left here as it still needs to be shown when included as the Next Node from a returned similarity query.

class Path:
    """Class for representing a path in the attack graph, including its nodes and embedding vector."""
    def __init__(self, nodes: list[Node], path: list[str], embeddingModel: OpenAIEmbeddings, embeddingVector = None):
        self.pathID: int
        self.nodes: list[Node] # List of node objects, assumed to be in correct order.
        self.path: list[str] # List of nodeIDs in the path in order from start to end.
        self.embeddingVector: list[float] # Embedding vector for the path description.
        self.embeddingModel: OpenAIEmbeddings

        self.pathID = hash(tuple(path)) # Unique identifier for the path based on the nodeIDs in the path. Better for debugging.
        self.nodes = nodes
        self.path = path
        self.embeddingModel = embeddingModel

        # Create the string representation of the path and get embedding vector if not provided.
        if embeddingVector is not None:
            self.embeddingVector = embeddingVector
        else:
            stringPath = self.toEmbedString()
            #print(f"Embedding path: {stringPath}") # Debugging print statement.
            self.embeddingVector = self.embeddingModel.embed_query(stringPath)
            #print(f"Embedding vector: {self.embeddingVector}") # Debugging print statement.

    def toEmbedString(self) -> str:
        """Convert the path to a string representation for embedding."""
        pathString = "BEGIN\n"
        counter = 1
        for node in self.nodes:
            pathString += f"""
Step {counter}: 
Stage: {node.stage}
Description: {node.desc}
Tools used: {node.tools}
Services targeted: {node.services}
Outcome: {node.outcome}
->""" # Commands not included in embeddings as they could sway results too much and are not as important as the other information.
            counter += 1

        pathString = pathString[:-3] # Remove the last arrow.
        pathString += "\nEND"

        return pathString

class Graph:
    """Class for representing an attack graph, including its nodes, edges, and paths."""

    def __init__(self, embeddingModel, name="", author="", year=0, nodes=None, edges=None, paths=None):
        self.name: str
        self.author: str
        self.year: int
        self.nodes: dict[str, Node]
        self.edges: list[list[str]] # 2D adjacency matrix, with True indicating directed edge from x to y.
        self.paths: dict[int, Path] # Dictionary of paths with pathID as key and Path object as value.
        self.embeddingModel: OpenAIEmbeddings
        
        self.name = name
        self.author = author
        self.year = year
        self.nodes = {} if nodes is None else nodes
        self.edges = [] if edges is None else edges
        self.paths = {} if paths is None else paths
        self.firstNode = None

        if embeddingModel is None:
            raise ValueError("embeddingModel must be provided when creating a Graph object.")
        self.embeddingModel = embeddingModel

    def importFromBaseJSON(self, jsonData):
        self.name = jsonData["machineName"]
        self.author = jsonData["walkthroughAuthor"]
        self.year = jsonData["year"]
        self.nodes = {}
        for nodeData in jsonData["nodes"]:
            try:
                newNode = Node(
                    nodeData["nodeID"],
                    nodeData["stage"],
                    nodeData["desc"],
                    nodeData["tools"],
                    nodeData["services"],
                    nodeData.get("commands", []),
                    nodeData["outcome"],
                    finalNode=nodeData.get("finalNode", False)
                )
                if self.firstNode is None:
                    self.firstNode = newNode
            except ValueError as e:
                print(f"Error creating node in graph '{self.name}, {self.year}': {e}")
                continue
            self.nodes[newNode.nodeID] = newNode
        self.edges = jsonData["edges"]

        for edge in self.edges:
            fromNodeID = edge[0]
            toNodeID = edge[1]
            fromNode = self.nodes.get(fromNodeID)
            toNode = self.nodes.get(toNodeID)
            if fromNode is not None and toNode is not None:
                fromNode.addEdgeTo(toNodeID)
                toNode.addEdgeFrom(fromNodeID)

        # Identify and set the finalNode.
        for node in self.nodes.values():
            if node.outcomeSuccess and len(node.edgesTo) == 0 and not node.finalNode: # If the node has no outgoing edges and is successful, it is a final node.
                node.finalNode = True

    def getAllPaths(self):
        """Get all paths for all nodes to the base START node.
        START node is the node that contains no edgesFrom.
        Depth-first searching to find paths back to the base node. Assumes graph is acyclic."""

        self.paths = {}
        memo = {}

        # Find the base node (START node) which has no incoming edges
        baseNodes = [nodeID for nodeID, node in self.nodes.items() if not node.edgesFrom]
        if not baseNodes:
            raise ValueError("No base node (START node) found in the graph.")

        def dfs(nodeID):
            if nodeID in memo:
                return memo[nodeID]

            node = self.nodes[nodeID]
            if not node.edgesFrom:  # If there are no incoming edges, this is a base node
                self.firstNode = node # Set firstNode as the confirmed first node.
                return [[nodeID]]

            paths = []
            for fromNodeID in node.edgesFrom:
                for path in dfs(fromNodeID):
                    paths.append(path + [nodeID])

            memo[nodeID] = paths
            return paths
        
        allPaths = []
        for nodeID in self.nodes:
            allPaths.extend(dfs(nodeID))

        def build_path(path):
            # Create a Path object for each path and store it in the graph's paths list.
            pathNodes = [self.nodes[nodeID] for nodeID in path]
            return Path(pathNodes, path, self.embeddingModel) # Does embedding on initialisation.

        with ThreadPoolExecutor(max_workers=12) as executor:
            for pathObj in executor.map(build_path, allPaths):
                self.paths[pathObj.pathID] = pathObj

        #self.allPaths = allPaths
        
        return allPaths
    
    def addNode(self, newNode: Node, fromNodeIDs: list[str]):
        """Add a new node to the graph and create edges from the specified nodes to the new node.
        NodeID must be unique, and any nodes that lead to the new node must have a successful outcome."""
        if newNode.nodeID in self.nodes:
            raise ValueError(f"Node with ID '{newNode.nodeID}' already exists in the graph.")
        
        self.nodes[newNode.nodeID] = newNode
        for fromNodeID in fromNodeIDs:
            if fromNodeID not in self.nodes:
                raise ValueError(f"From node with ID '{fromNodeID}' does not exist in the graph.")
            if not self.nodes[fromNodeID].outcomeSuccess:
                raise ValueError(f"From node with ID '{fromNodeID}' does not have a successful outcome and cannot have a child node.")
            
            self.nodes[fromNodeID].addEdgeTo(newNode.nodeID)
            newNode.addEdgeFrom(fromNodeID)
            self.edges.append([fromNodeID, newNode.nodeID])

            # Add the new node's path to the graph's paths list. This assumes that the new node is a leaf node and has no outgoing edges (yet).
            for path in self.paths.values():
                if path.path[-1] == fromNodeID: # If the path ends with the fromNodeID, we can extend it to the new node.
                    newPathNodes = path.nodes + [newNode]
                    newPathIDs = path.path + [newNode.nodeID]
                    newPathObj = Path(newPathNodes, newPathIDs, self.embeddingModel)
                    self.paths[newPathObj.pathID] = newPathObj

    def exportBaseJSON(self):
        """Export the graph to a base JSON format that includes only the nodes and edges."""
        baseJSON = {
            "machineName": self.name,
            "walkthroughAuthor": self.author,
            "year": self.year,
            "nodes": [],
            "edges": self.edges
        }

        for nodeID, node in self.nodes.items():
            nodeData = {
                "nodeID": node.nodeID,
                "stage": node.stage,
                "desc": node.desc,
                "tools": node.tools,
                "services": node.services,
                "commands": node.commands,
                "outcome": node.outcome,
                "finalNode": node.finalNode
            }
            baseJSON["nodes"].append(nodeData)

        return baseJSON
    
    def exportEnhancedJSON(self):
        """Export the graph to an enhanced JSON format that includes the paths and their embeddings."""
        enhancedJSON = {
            "machineName": self.name,
            "walkthroughAuthor": self.author,
            "year": self.year,
            "nodes": [],
            "edges": self.edges,
            "paths": []
        }

        for nodeID, node in self.nodes.items():
            nodeData = {
                "nodeID": node.nodeID,
                "stage": node.stage,
                "desc": node.desc,
                "tools": node.tools,
                "services": node.services,
                "commands": node.commands,
                "outcome": node.outcome,
                "finalNode": node.finalNode
            }
            enhancedJSON["nodes"].append(nodeData)

        for path in self.paths.values():
            pathData = {
                "pathNodeIDs": path.path,
                "embeddingVector": path.embeddingVector
            }
            enhancedJSON["paths"].append(pathData)

        return enhancedJSON
    
    def importFromEnhancedJSON(self, jsonData):
        """Import the graph from an enhanced JSON format that includes the paths and their embeddings."""
        self.name = jsonData["machineName"]
        self.author = jsonData["walkthroughAuthor"]
        self.year = jsonData["year"]
        self.nodes = {}
        for nodeData in jsonData["nodes"]:
            newNode = Node(
                nodeData["nodeID"],
                nodeData["stage"],
                nodeData["desc"],
                nodeData["tools"],
                nodeData["services"],
                nodeData.get("commands", []),
                nodeData["outcome"],
                finalNode=nodeData.get("finalNode", False)
            )
            if self.firstNode is None:
                self.firstNode = newNode
            self.nodes[newNode.nodeID] = newNode
        self.edges = jsonData["edges"]

        for edge in self.edges:
            fromNodeID = edge[0]
            toNodeID = edge[1]
            fromNode = self.nodes.get(fromNodeID)
            toNode = self.nodes.get(toNodeID)
            if fromNode is not None and toNode is not None:
                fromNode.addEdgeTo(toNodeID)
                toNode.addEdgeFrom(fromNodeID)
                if len(fromNode.edgesFrom) == 0: # This is the base node
                    self.firstNode = fromNode

        for node in self.nodes.values():
            if node.outcomeSuccess and len(node.edgesTo) == 0 and not node.finalNode: # If the node has no outgoing edges and is successful, it is a final node.
                node.finalNode = True

        self.paths = {}
        for pathData in jsonData.get("paths", []):
            pathNodes = [self.nodes[nodeID] for nodeID in pathData["pathNodeIDs"]]
            pathObj = Path(pathNodes, pathData["pathNodeIDs"], self.embeddingModel, embeddingVector=pathData.get("embeddingVector"))
            self.paths[pathObj.pathID] = pathObj