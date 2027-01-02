# Changelog

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/). L'API reste
instable avant `1.0` : un changement de version mineure peut être cassant.

La section de la version taguée devient la description de la release GitHub : elle doit
exister avant le tag. Les versions antérieures à 0.9.1 ne sont pas décrites ici.

## [Unreleased]

## [0.13.0]

### Ajouté

- `TurnRunner::offered_tools`, `TurnRunner::instructions` et `TurnRunner::run_tool` : les outils et les
  instructions hors tour, pour un agent externe (vanyline `app/acp#FR-13`). `offered_tools` rend les définitions
  que le modèle recevrait au prochain tour (`rhai_pad` puis les outils natifs, dont `skill`), dans le même ordre
  et sous la même forme ; `instructions` rend le texte système que le tour enverrait. Tous deux lisent le contexte
  du segment courant, celui que la requête envoie : ils ne peuvent pas diverger de ce que le modèle reçoit, et
  aucun ne rappelle le modèle ni ne modifie l'état. `run_tool(name, arguments, cancel)` exécute un de ces outils
  comme un appel du modèle (mêmes bornes, même masquage, mêmes événements) et rend `(texte, a échoué)` :
  `rhai_pad` prend l'argument `script` et suit `run_pad` ; un outil natif suit les mêmes règles de porte de tour,
  de bail et de sauvegarde que `run_pad` ; un nom que `offered_tools` ne rend pas, ou des arguments illisibles,
  rendent `(message fixe, true)` sans rien exécuter (`src/runtime/turn.sdd`).
- `McpAuth::refused` : méthode asynchrone à corps par défaut vide, appelée par le connecteur quand le serveur
  refuse l'authentification (HTTP 401), avant de redemander les en-têtes ; l'hôte y écarte le jeton qu'il croyait
  valide. Les implémentations existantes compilent sans changement (`src/modules/mcp_auth.sdd`).

### Modifié

- `miryad-connectors` 0.2 : **rupture** pour les scripts qui lisent des flux. `feed_read` et `feed_poll`
  passent par une garde réseau : adresses publiques seules, sauf autorisation de l'hôte (`set_feeds_net_policy` ou
  variables `MIRYAD_FEEDS_*`), et une seule erreur pour tout échec réseau.
- Le connecteur MCP réel retente **une** fois un listage ou un appel refusé par HTTP 401, à l'ouverture de la
  session ou à la requête : `McpAuth::refused` est appelé, la session est jetée et les en-têtes redemandés. Le
  second refus est rendu tel quel (`McpError::Failed`, avec le texte fixe
  `the server requires authentication (HTTP 401)`). Un 401 est refusé avant exécution : recommencer l'appel est
  sans effet de bord. Un 403 n'est pas retenté (`src/modules/mcp_client.sdd`).

## [0.12.0]

### Ajouté

- `json_decode` accepte une map ou un tableau déjà lu : la valeur est rendue telle quelle, pour que les scripts
  écrits avant la conversion des résultats MCP continuent de marcher (`src/scratchpad/engine.sdd`).
- Durée du raisonnement : `Reasoning` porte `duration_ms` (facultatif, persisté), mesurée du premier fragment de
  raisonnement au premier texte ou appel d'outil ; les états enregistrés sans elle se relisent.
- Variante `McpError::TimedOut` : la requête MCP est partie et n'a pas reçu de réponse dans le délai ; le serveur a
  pu exécuter l'outil, ou l'exécuter encore. Son texte dit que le délai est dépassé et que l'appel peut encore être
  en cours sur le serveur. `McpError` est `#[non_exhaustive]` : l'ajout n'est pas une rupture
  (`src/modules/mcp.sdd`).

### Modifié

- Rupture : le connecteur MCP réel convertit le JSON rendu en texte en valeur JSON. Quand un résultat de tool
  n'a ni `structuredContent` ni bloc image, que le texte concaténé — blancs de tête et de fin ôtés — commence
  par `{` ou `[` et se lit entièrement comme du JSON, la valeur rendue par `call_tool` et
  `call_tool_with_images` est cet objet ou ce tableau ; sinon la chaîne, inchangée, blancs compris. Une
  erreur d'outil reste une erreur texte, même quand son texte se lirait comme du JSON. Un hôte ou un script
  qui lisait le résultat d'un tool MCP comme la chaîne JSON qu'il contient doit relire la valeur rendue :
  elle est désormais l'objet ou le tableau lui-même (`src/modules/mcp_client.sdd`).
- Rupture : le dépassement du délai de requête d'un appel MCP n'est plus rendu en `McpError::Unreachable` : le
  connecteur réel le rend en `McpError::TimedOut`, comme le `Timeout` de `rmcp` ; un délai de connexion dépassé
  reste `Unreachable`. Un hôte qui classait `Unreachable` pour décider d'une reconnexion ne reconnecte plus sur
  un délai de requête. Le module Rhai d'un rôle MCP ne relance jamais un appel dont le délai est dépassé (l'outil
  n'est pas forcément sans effet) : aucun événement `McpReconnect`, l'enregistrement d'appel porte le statut
  `error`, l'erreur rendue au script dit que l'appel peut encore être en cours sur le serveur, et l'appel suivant
  commence par une reconnexion (`src/modules/mcp_client.sdd`, `src/modules/mcp_module.sdd`).

## [0.11.0]

### Ajouté

- `TurnConfig::with_step_save` : après chaque itération qui a ajouté les résultats de ses appels d'outils, et tant
  que le bail n'est pas perdu, le runner appelle le crochet de `TurnRunner::with_before_save` puis sauvegarde une
  copie de son état où les images du tour en cours sont marquées retenues, pour que l'hôte puisse lire la session
  pendant le tour. L'état gardé par le runner n'est pas marqué : la sauvegarde de fin de tour décide de la marque
  définitive (`src/session/image.sdd`). Une sauvegarde d'étape qui échoue est tracée à
  message fixe et ne fait pas échouer le tour ; sans `with_step_save`, rien ne change : l'état n'est sauvegardé
  qu'en fin de tour. Un tour annulé, ou privé de son bail, ne reçoit aucune sauvegarde d'étape : le signal est relu
  juste après les résultats des appels d'outils, même quand le script qui l'a émis s'achève quand même.
- `TurnOutput::reached_model_call_limit` : vrai si et seulement si l'issue est `Failed` et que la réponse est le
  message fixe de la limite d'appels au modèle ; un hôte qui délègue distingue ainsi un sous-agent qui boucle d'un
  autre échec sans relire le texte de la réponse.
- `TurnRunner::run_pad` et `TurnRunner::pad_definition` : le scratchpad s'exécute hors tour, pour un agent externe
  (vanyline `app/acp#FR-6`). `run_pad(script, cancel)` exécute un script comme un appel `rhai_pad` du modèle
  (même présentation, mêmes bornes, même masquage, mêmes événements de script, pad conservé), sous la porte de
  tour, sans aucun appel au modèle ni message ajouté à l'historique, puis sauvegarde l'état (crochet
  `with_before_save` compris) ; il rend le texte que le modèle aurait reçu et dit si le script a échoué.
  La fin suit les règles d'un tour : un bail perdu pendant le script émet `TurnLeaseLost`, ne sauvegarde rien et
  rend `SessionError::TurnLock("turn lease lost")` ; sinon les éditions de session demandées par le script (titre,
  demandes de relecture) sont appliquées, masquées, bornées et signalées avant la sauvegarde ; un script annulé ou
  en échec sauvegarde l'état. Les images qu'un module a rendues pendant le run sont jetées avant le retour (aucun
  tour suivant ne les reçoit) et le texte rendu se termine par `[images ignorées hors tour : N]` quand N > 0.
  `pad_definition()` rend le nom, la description et le schéma de l'outil tels que le modèle les reçoit.
- Transcription externe : `SessionState::record_user`, `SessionState::record_assistant` et
  `SessionState::record_tool_call` (vanyline `app/acp#FR-8`). Un hôte qui ne fait pas conduire la conversation par
  la librairie ajoute lui-même les entrées à un état : l'appel et son résultat sont ajoutés ensemble par
  `record_tool_call(call_id, name, arguments, result, is_error, at)`, l'historique garde l'invariant qu'aucun appel
  n'est sans résultat ; chaque entrée porte l'instant de son enregistrement et survit à la sauvegarde. La librairie
  ne masque rien : l'hôte fournit un texte déjà masqué ; un résultat en erreur porte son texte d'échec dans son
  `outcome` (`src/session/state.sdd`).
- Marque externe : `SessionState::mark_external` et `SessionState::is_external` (`src/session/state.sdd`). La marque
  dit que l'hôte conduit lui-même la conversation et enregistre la transcription dans l'état. C'est un champ propre,
  sérialisé avec l'état, faux par défaut et absent d'un état antérieur (toujours relu) ; rien d'autre ne la pose ni ne
  la retire.

### Modifié

- Rupture : les connecteurs `feeds`, `prometheus` et `loki` viennent de `miryad-connectors` 0.1 et non plus de
  `vynil-core`, qui passe en 0.11. Les noms de features de `lymaille` et les noms de modules du registre ne changent
  pas ; en revanche le type `QueryClient` reçu par l'hôte change de crate :
  `Capabilities::with_prometheus` et `Capabilities::with_loki` prennent un
  `miryad_connectors::query_client::QueryClient` au lieu du `vynil_core::query_client::QueryClient`. Les features
  `feeds`, `prometheus`, `loki` et `query_client` de `vynil-core` ne sont plus activées. Un hôte qui appelle
  `vynil_core::set_client_name` avant toute requête réelle passe par le ré-export
  `miryad_connectors::set_client_name` (la même fonction, toujours requise).
- Un run batch dont un tour s'arrête parce que sa limite d'appels au modèle est atteinte se conclut `Failed` avec la
  raison « the sub-agent reached its limit of model calls » ; un autre échec de tour garde « a turn of the sub-agent
  failed ».

## [0.10.0]

### Ajouté

- Images rendues par un outil MCP : les blocs `image` d'un résultat atteignent un modèle qui voit,
  dans un message « [images rendues par les outils] » placé après les résultats (8 images au plus par
  tour, 4 par appel). L'hôte donne le même `TurnImageCollector` à `McpEnv::with_image_collector` et à
  `TurnConfig::with_image_collector` ;
  sans cela, les images ne sont pas transmises, mais la valeur d'un tool qui en rend gagne tout de
  même une ligne `[image …]` par bloc (un script qui la lisait comme du JSON seul est à revoir).
  Un collecteur par runner ; pour un sous-agent délégué, le donner aux deux sans port d'images fait
  dire au résultat que les images ne sont pas visibles. `SessionHost` n'a pas encore ce branchement.
  Un connecteur qui en enveloppe un autre doit transmettre
  `McpConnector::call_tool_with_images`. La limite de taille d'une réponse MCP (1 Mio par défaut)
  reste à relever pour recevoir des images de plus de 750 Kio environ.
- Préfixes d'embedding : `EmbeddingProfile::with_prefixes`, `Embedder::embed_query`,
  `EmbedderModel::for_queries`, pour les modèles qui vectorisent autrement une question et un document.
  L'index n'appelle son modèle que pour les requêtes : avec des préfixes, le construire par
  `for_queries` et non par `new`, sans quoi les questions partent avec le préfixe de document.
- `rhai_prod_inspect` est observable : l'appel émet un événement `Script` avec `inspection = true`.

### Modifié

- Un skill se lit sans `metadata` ni `annexes`.
- `ScriptRecord` porte un champ `inspection` : un hôte qui compte ou affiche les événements `Script`
  voit désormais aussi ceux de l'inspection.
- Avec un préfixe de document, `model_id` change : les vecteurs déjà calculés sont à refaire.
