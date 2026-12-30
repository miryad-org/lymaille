# Changelog

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/). L'API reste
instable avant `1.0` : un changement de version mineure peut être cassant.

La section de la version taguée devient la description de la release GitHub : elle doit
exister avant le tag. Les versions antérieures à 0.9.1 ne sont pas décrites ici.

## [Unreleased]

## [0.10.0]

### Ajouté

- Images rendues par un outil MCP : les blocs `image` d'un résultat atteignent un modèle qui voit,
  dans un message « [images rendues par les outils] » placé après les résultats (8 images au plus par
  tour, 4 par appel). `McpConnector::call_tool_with_images` (corps par défaut : sans image).
- Préfixes d'embedding : `EmbeddingProfile::with_prefixes`, `Embedder::embed_query`,
  `EmbedderModel::for_queries`, pour les modèles qui vectorisent autrement une question et un document.
- `rhai_prod_inspect` est observable : l'appel émet un événement `Script` avec `inspection = true`.

### Modifié

- Un skill se lit sans `metadata` ni `annexes`.
- `ScriptRecord` et `EventKind::Script` portent un champ `inspection` : un hôte qui les construit ou
  les filtre champ par champ doit l'ajouter.
- Avec un préfixe de document, `model_id` change : les vecteurs déjà calculés sont à refaire.
