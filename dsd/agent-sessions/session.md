# Solution Design: Session

## Objectif

Gérer le cycle de vie d'une session : création, exécution de tours, persistance, restauration, annulation et émission
d'événements. La Solution définit les traits de stockage que l'hôte implémente.

## Contexte applicable du domaine

`agent-sessions#CON-1` impose une librairie pure : la persistance passe par des traits. `agent-sessions#DEC-3` précise
que les connexions MCP ne sont pas persistées. `agent-sessions#NFR-2` impose un tour actif au plus par session.
`agent-sessions#FR-3`, `agent-sessions#FR-4` et `agent-sessions#FR-5` définissent événements, annulation et
non-interruption sur le temps.

## Exigences fonctionnelles

- **FR-1 - MUST:** La librairie définit un trait de stockage de session que l'hôte implémente ; elle n'écrit jamais
  elle-même.
    - **Source:** agent-sessions#CON-1
    - **Verified by:** `AC-1`

- **FR-2 - MUST:** L'état persisté d'une session comprend l'historique (raisonnement compris, avec l'émetteur qui seul peut le rejouer), les variables du scratchpad (sérialisation
  serde), le texte source des fonctions définies, la todo, les watchers, les minuteurs (`agent-sessions/delegation#FR-12`), les handles des runs de sous-agents en cours (`agent-sessions/delegation#FR-14`), les compteurs de tokens, la
  référence à l'agent avec l'empreinte de sa définition et au ToolsetContext (jamais de secret, `agent-sessions#CON-3`), une version de format et la
  version de chaque toolset utilisé, la nature de la session (`Work`, `Config` ou `Sub`, `agent-sessions#BR-8`) et, pour un sous-agent, l'identifiant de la session parente ; pour une session `Config`, la cible d'inspection courante, que la restauration retrouve.
    - **Source:** user instruction, 2026-10-24
    - **Verified by:** `AC-1`

- **FR-3 - MUST:** À la restauration, les fonctions sont recompilées depuis leur source ; une définition qui échoue
  n'empêche pas la restauration du reste, et la liste des définitions cassées est signalée au LLM par un message système.
    - **Source:** user instruction, 2026-10-24
    - **Verified by:** `AC-2`

- **FR-4 - MUST:** Au plus un tour est actif par session au sein d'un processus. Entre processus, l'exclusion est celle de la
  porte de tour que l'hôte fournit, le cas échéant (FR-17).
    - **Source:** agent-sessions#NFR-2

- **FR-5 - MUST:** Un tour en cours est annulable par un handle d'annulation rendu à l'hôte au lancement.
    - **Source:** agent-sessions#FR-4

- **FR-6 - SHOULD:** Un tour qui dépasse un délai configurable émet un événement `Overrun` sans être interrompu.
    - **Source:** agent-sessions#FR-5

- **FR-7 - MUST:** Pendant le backoff qui suit une erreur transitoire du moteur d'inférence (`agent-sessions#FR-6`), le tour reste
  annulable et l'historique n'est pas altéré par l'appel échoué. Le backoff démarre à 1 s et double à chaque réessai.
    - **Source:** agent-sessions#FR-6, agent-sessions#FR-4
    - **Verified by:** `AC-3`

- **FR-8 - MUST:** Chaque script exécuté produit un événement d'audit portant la session, l'agent, le texte complet du
  script, son résultat tronqué au plafond de rendu avec la taille d'origine, sa durée et l'erreur éventuelle ; chaque
  appel MCP produit un événement portant le rôle, la fonction, les arguments, le statut et la durée. La librairie masque
  mécaniquement dans ces événements les secrets qu'elle détient (`agent-sessions#CON-3`).
    - **Source:** user instruction, 2026-10-24
    - **Verified by:** `AC-4`

- **FR-9 - MUST:** Le format de session étiquette le type réel des valeurs que JSON ne distingue pas (`char`, `blob` et
  tout autre type identifié), pour une restauration fidèle. Une valeur non sérialisable est exclue avec l'avertissement de
  `agent-sessions/scratchpad#FR-7`.
    - **Source:** user instruction, 2026-10-24 ; Observed in: spikes/rhai-1-25 (`persistence`, S8)
    - **Verified by:** `AC-5`

- **FR-10 - MUST:** Une session se restaure toujours avec les définitions courantes, figées ensuite pour le nouveau segment
  (`agent-sessions/toolsets#FR-16`). Un message système signale au LLM ce qui
  a changé depuis la sauvegarde : une version majeure de toolset différente, une définition d'agent dont l'empreinte
  diffère de celle enregistrée, un toolset plus ancien que celui de la sauvegarde. Les évolutions mineures du format de
  session n'ajoutent que des champs optionnels ; seule une version majeure incompatible refuse la restauration.
    - **Source:** user instruction, 2026-10-24
    - **Verified by:** `AC-6`

- **FR-11 - MUST:** Au début de chaque segment de contexte (début de session, sortie de compaction, restauration), la session
  persiste le contexte tel que le modèle l'a reçu : le prompt système rendu, les définitions des tools natifs (`rhai_pad` et `skill`) et le profil
  de modèle résolu (identifiant et mode de rejeu du raisonnement). Une restauration qui re-rend le prompt avec des
  définitions plus récentes (FR-10) ne remplace pas ce qui a été envoyé auparavant. Un nouveau segment de restauration n'est
  ouvert que lorsque le contexte apporté diffère du dernier segment persisté ; à contexte identique rien n'est ajouté.
    - **Source:** user instruction, 2026-10-24 ; agent-sessions#DEC-12 ; contenu confirmé, user instruction, 2026-10-27 ; ouverture
      du segment seulement sur contexte différent, `miryad-org/lymaille#23`, user instruction, 2026-12-01
    - **Verified by:** `AC-7`, `AC-16`

- **FR-12 - MUST:** L'historique persisté garde chaque message tel que le modèle l'a reçu ou produit : sorties de `rhai_pad`
  après plafonnement et troncature, sorties de `skill`, raisonnement avec son émetteur, appels d'outils. Les frontières de segment
  (compaction, restauration) y sont marquées ; seule une compaction borne l'historique envoyé au modèle, une frontière de
  restauration est une marque qui ne masque rien.
    - **Source:** user instruction, 2026-10-24 ; agent-sessions#DEC-12 ; règle de coupe, `miryad-org/lymaille#23`, user instruction, 2026-12-01
    - **Verified by:** `AC-7`, `AC-16`

- **FR-13 - MUST:** Chaque tour et chaque run enregistre des signaux de qualité exploitables après coup : issue (résultat
  valide, échec ou annulation), nombre d'erreurs Rhai et de corrections, agent producteur du run, sous-agent et étape de
  workflow concernés, versions de toolsets et profil de modèle.
    - **Source:** user instruction, 2026-10-24 ; agent-sessions#DEC-12 ; référence de l'agent pour exclure les sessions de
      l'agent de configuration du filtrage des candidatures (`agent-sessions#DEC-13`), user instruction, 2026-10-26 ;
      liste des signaux confirmée, user instruction, 2026-10-27
    - **Verified by:** `AC-8`

- **FR-14 - MUST:** Un message utilisateur reçu pendant un tour actif n'ouvre pas de nouveau tour : il est injecté dans
  l'historique avant la prochaine requête d'inférence de ce tour, jamais entre un `tool_call` et son résultat, et la
  condition de compaction (`agent-sessions/context-window#FR-2`) l'inclut. Reçu hors tour, il en ouvre un.
    - **Source:** user instruction, 2026-10-25
    - **Verified by:** `AC-9`

- **FR-15 - MUST:** L'hôte peut étiqueter, pendant ou après la session, la session, un tour ou un run (par exemple en
  réponse à une question posée à l'utilisateur en cours de session). Une étiquette est une entrée ajoutée à la session,
  jamais une modification : libellé tiré d'un vocabulaire que l'hôte définit, émetteur (humain ou automatique) et date
  posés par la librairie, persistée avec la session. La librairie n'impose ni le moment ni la forme de la question, qui
  relèvent de l'hôte ; elle émet déjà les fins de tour et de run qui servent de points d'accroche.
    - **Source:** user instruction, 2026-10-26 ; agent-sessions#DEC-13 ; granularité et vocabulaire d'étiquettes libres (définis par l'hôte) confirmés, user instruction, 2026-10-27
    - **Verified by:** `AC-10`

- **FR-16 - MUST:** Un tour ne se termine jamais valide sans réponse. Une réponse du modèle qui n'a ni texte ni appel
  d'outil, quelle que soit sa raison de fin, est écartée : elle n'entre pas dans les messages envoyés au modèle. La
  librairie relance alors le modèle une seule fois, avec un message correctif ajouté à l'historique ; si la relance est elle aussi
  vide, le tour échoue avec un message fixe. Chaque réponse vide produit un événement. Une réponse coupée par la limite de
  sortie sans texte ni appel d'outil échoue sans relance (même limite, même coupure). Dans les deux cas, le raisonnement
  produit jusque-là (complet pour une réponse vide, partiel pour une réponse coupée) est conservé dans l'historique avec son
  émetteur, marqué comme écarté (vide ou tronqué) et masqué des secrets ; il n'est jamais renvoyé au modèle et se lit à
  l'audit et au diagnostic (FR-12).
    - **Source:** `miryad-org/lymaille#1` (famille Qwen3.x : l'appel d'outil écrit dans le bloc de raisonnement, réponse vide
      jugée valide, 1 occurrence sur 25 exécutions) et `#2` (raisonnements de 40 000 caractères coupés par la limite de
      sortie, échec impossible à diagnostiquer), 2026-11-03 ; relance unique puis échec, user instruction, 2026-11-03
    - **Verified by:** `AC-11`, `AC-12`

- **FR-17 - MUST:** La porte de tour est un trait que l'hôte peut remplacer ; l'implémentation en mémoire, qui garantit un tour
  actif par session au sein d'un processus, reste le défaut et garde son comportement. Une porte demande un permis par session :
  la demande est asynchrone, ne bloque pas sur un tour déjà actif (refus immédiat, `TurnActive`) et peut échouer pour une
  raison propre à l'hôte (erreur typée). Le permis se relâche à sa destruction, y compris sur erreur ou annulation, et porte un
  signal de perte de bail que seule l'implémentation de l'hôte déclenche. Quand le signal se déclenche pendant un tour, le tour
  est annulé comme par le handle d'annulation de l'hôte (FR-5), l'issue est `Cancelled`, l'événement `TurnLeaseLost` est
  émis avant `TurnEnded`, et l'état du tour n'est pas sauvegardé : une autre réplique peut déjà tenir la session, et la reprise
  est celle de la dernière sauvegarde, comme après un arrêt brutal du processus. Le renouvellement et l'expiration du bail
  relèvent de l'hôte.
    - **Source:** `miryad-org/lymaille#12` (miryad-core#81) ; forme du trait (acquisition asynchrone et non bloquante) et perte de
      bail (signal, tour annulé, pas de sauvegarde), user instruction, 2026-11-13 ; agent-sessions#DEC-14
    - **Verified by:** `AC-13`, `AC-14`

- **FR-18 - MUST:** L'enregistrement d'un script exécuté (événement `Script`) porte, quand le script a échoué, la classe de l'erreur
  (`scratchpad` FR-15) et la position (ligne, colonne) que Rhai a fournie, en plus du texte masqué. Les deux sont facultatifs : un
  script réussi, ou une erreur sans position, ne les pose pas, et un événement écrit avant ce changement se relit sans eux. Un hôte
  qui indexe les erreurs de script n'a plus à les reconstituer.
    - **Source:** `miryad-org/lymaille#14` point 1, 2026-11-17
    - **Verified by:** `AC-15`

- **FR-19 - MUST:** Chaque message ajouté à l'historique persisté porte l'instant de son ajout, pris à l'horloge injectée
  (`agent-sessions#NFR-1`), persisté avec la session et lisible par l'hôte. C'est un champ optionnel : une session sauvegardée avant
  ce changement reste lisible et ses messages ne portent pas d'instant. L'horodatage n'entre ni dans la requête envoyée au modèle
  ni dans l'estimation de tokens.
    - **Source:** `miryad-org/lymaille#26`, 2026-12-01
    - **Verified by:** `AC-17`

- **FR-20 - MUST:** La librairie fournit une façade de montage de session complète, construite à partir de ce que seul l'hôte
  possède (définition d'agent, ToolsetContext résolu, capacités brutes, stores, fournisseur d'inférence, horloge, événements,
  résumeur de compaction éventuel) : modules et outils natifs selon la nature de la session, `session_context()`, prompt système
  rendu, définitions des outils natifs du segment, compaction. Les briques actuelles restent publiques pour un hôte qui compose à
  la main ; la façade ne cite au modèle aucun élément qu'elle ne monte pas. Un module de la table que l'hôte n'équipe pas est un
  échec de montage, sauf retrait déclaré par l'hôte ; un toolset qui échoue à l'assemblage est écarté seul et signalé, la session se
  monte avec les autres (`DEC-2`).
    - **Source:** `miryad-org/lymaille#28`, 2026-12-01 ; amendée le 2026-12-02 (revue avant tag 0.5.0, `DEC-2`)
    - **Verified by:** `AC-18`, `AC-19`

- **FR-21 - MUST:** Quand le profil résolu active les événements de raisonnement, les fragments de raisonnement reçus en flux produisent des `ReasoningDelta { turn, text }` dans l'ordre, dans la limite du plafond du profil ; le texte est masqué et ce plafond borne le cumul des fragments du tour, sans modifier l'historique persisté ni le mode de rejeu. La relecture utilise le raisonnement agrégé déjà conservé dans l'historique, sans événement de relecture dédié. Pour un fournisseur sans flux typé, le raisonnement final suit ce même canal en direct en un fragment agrégé en fin de flux (`miryad-org/lymaille#48`, décision du développeur principal du 2026-12-20).
    - **Source:** `miryad-org/lymaille#48` ; user instruction, 2026-12-20
    - **Verified by:** `AC-20`, `AC-21`, `AC-24`

- **FR-22 - MUST:** Chaque tour qui a émis `TurnStarted` émet une fois `TurnStats` avant `TurnEnded`, quelle que soit son issue. L'événement porte les durées totale, d'inférence et d'outils en millisecondes, le nombre d'étapes (appels d'inférence du runner principal, réessais compris, résumeur de compaction exclu), les cumuls prompt et complétion, les jetons de raisonnement quand le serveur les rapporte, le TTFT par tentative et sa moyenne, et le débit de génération. Le TTFT est mesuré au premier fragment texte par l'horloge injectée et le débit est celui du décodage : jetons de complétion rapportés, divisés par la durée qui va du premier fragment généré (texte ou raisonnement) à la fin de l'appel, sur les seules tentatives à usage rapporté et de durée de décodage d'au moins 50 ms, exprimé en millièmes de jeton par seconde ; aucune donnée absente n'est inventée et aucun appel serveur supplémentaire n'est fait (`miryad-org/lymaille#49`, décision du développeur principal du 2026-12-20).
    - **Source:** `miryad-org/lymaille#49` ; user instruction, 2026-12-20
    - **Verified by:** `AC-22`, `AC-23`

## Décisions

- **DEC-1 - Collisions d'écriture laissées au stockage**
    - **Context:** le stockage cible est PostgreSQL dans l'immense majorité des cas.
    - **Decision:** la gestion des écritures concurrentes en multi-processus revient à l'implémentation du trait ; la
      librairie ne garantit que l'exclusion intra-processus (FR-4).
    - **Consequences:** le trait est un `load` et un `save` simples, sans jeton de version ; la librairie ne détecte aucun
      conflit entre processus. Avec plusieurs réplicas, deux processus peuvent charger la même session et le dernier
      `save` l'emporte : l'unicité d'une session entre processus est garantie par l'hôte (`agent-sessions#CON-7`).
    - **Amendé le 2026-11-13 (`agent-sessions#DEC-14`):** la librairie reste sans détection de conflit d'écriture du stockage ;
      en revanche, l'unicité du tour actif entre processus peut être fournie par une porte de tour partagée que l'hôte branche
      (FR-17). Un hôte sans porte partagée garde la responsabilité décrite ci-dessus.
    - **Source:** user instruction, 2026-10-24

- **DEC-2 - Façade : l'oubli échoue, le défaut d'un toolset n'échoue pas**
    - **Context:** revue de la 0.5.0 avant tag (2026-12-02). La première livraison de la façade laissait un module de la table
      non équipé simplement absent du moteur : c'est le symptôme même de `miryad-org/lymaille#28` (agents sans mémoire sans
      qu'aucune erreur ne le dise). À l'inverse, elle faisait échouer tout le montage au premier toolset en échec d'assemblage :
      un seul toolset hérité (skill `rhai-pad` désérialisé, `miryad-org/lymaille#24`) rendait la session inutilisable, contre la règle
      d'@assemble qui écarte le fautif seul.
    - **Decision:** (1) un module de la table de la nature dont l'équipement n'est pas fourni est une erreur de montage qui le
      nomme ; l'hôte qui s'en passe volontairement le déclare par un retrait explicite. (2) un toolset en échec d'assemblage est
      écarté seul : ni présenté, ni cité par `skill` ; un événement le nomme avec la raison de l'échec, la session se monte avec
      les autres. Seule l'incompatibilité du contexte avec les exigences des toolsets retenus reste un refus de montage.
    - **Consequences:** l'oubli d'équipement est visible à la première exécution, pas en production ; un hôte qui n'équipe pas
      un module le dit dans son code. L'écart d'un toolset est un fait observable par le canal d'événements, sans changer la
      signature de montage. Décision du développeur principal le 2026-12-02.
    - **Amendé le 2026-12-02 (lymaille 0.5.1, défaut de la 0.5.0) :** la façade tirait la référence des portées `user` et `shared`
      des rôles de même nom du contexte et rendait une référence vide quand le rôle n'était pas lié : tous les utilisateurs d'un
      tel hôte partageaient une même mémoire. Un niveau de mémoire sans référence compte désormais comme non équipé, et le module
      de mémoire refuse tout appel sur une portée `user` ou `shared` sans référence, pour un hôte qui compose à la main aussi.
      La 0.5.0 est retirée (`yank`). Les portées explicites et l'index par niveau restent à `miryad-org/lymaille#29` (0.6).

## Extension réservée : export de données d'entraînement

Idée consignée, hors du premier jalon et sans exigence d'export : le besoin d'une LoRA n'est pas avéré. Seule la capture
(FR-11 à FR-13) est exigée, parce qu'elle est coûteuse à rattraper alors que l'export se greffe ensuite sans rien casser.
Les données capturées restent soumises à `agent-sessions#CON-3` et à la persistance par traits de `agent-sessions#CON-1`.

Pistes pour le jour où le besoin se confirmera :

- l'unité d'une ligne serait un segment de contexte, avec un indicateur « entraînable » sur chaque message produit par le
  modèle ;
- la crate attacherait les signaux de qualité (FR-13) et laisserait l'hôte filtrer ;
- l'export serait un opt-in par session, avec le masquage des secrets et un hook de rédaction fourni par l'hôte ;
- le format serait une structure neutre de type chat (messages, raisonnement, appels d'outils, définitions des tools natifs), le
  gabarit du modèle cible étant appliqué par l'outil d'entraînement ;
- avant tout entraînement, mesurer le taux de réussite du modèle de base sur le jeu de tâches de référence, qui ne doit pas
  servir d'entraînement.

Source: user instruction, 2026-10-24

## Questions ouvertes

- **Décidé:** forme du retour de texte vers l'hôte pendant un tour : les fragments de streaming sont des événements du canal
  de `agent-sessions#FR-3` ; la réponse complète figure dans l'événement de fin de tour. Pas de flux dédié.
    - **Source:** user instruction, 2026-10-27
- **Décidé:** les types `Dynamic` étiquetés restent `char` et `blob` en plus des types que JSON distingue. Les horodatages et
  décimaux sont hors périmètre tant qu'aucun besoin n'est établi ; une valeur non prise en charge à la sérialisation rend une
  erreur explicite, jamais une perte silencieuse. Le `blob` s'encode en base64.
    - **Source:** user instruction, 2026-10-27

## Acceptation

- **AC-1:** Une session sauvegardée via un stockage simulé puis rechargée restitue historique, variables, fonctions et
  todo ; ses Memory de niveau session, lues par le trait Memory (`agent-sessions/modules#FR-2`), restent accessibles.
- **AC-2:** Restaurer une session dont une fonction référence une API de toolset disparue restaure les variables et les
  autres fonctions, et le premier message système lui signale la fonction cassée.
- **AC-3:** Une annulation émise pendant un backoff termine le tour sans ajouter de message d'erreur à l'historique.
- **AC-4:** Un script qui appelle un MCP authentifié produit un événement de script et un événement d'appel MCP,
  tronqués au plafond de rendu et sans aucun secret.
- **AC-5:** Une session portant un `char`, un `blob` et un entier, sauvegardée puis restaurée, rend des valeurs du même type
  que l'original.
- **AC-6:** Une session restaurée après modification de sa définition d'agent, ou avec un toolset d'une autre version
  majeure, reçoit un message système qui nomme le changement et reprend avec les définitions courantes.
- **AC-7:** Une session compactée puis restaurée après modification de l'agent permet de reconstituer, pour chaque segment, le
  prompt système, les définitions des tools et le profil de modèle tels qu'ils ont été envoyés, ainsi que les sorties de `rhai_pad`
  telles que le modèle les a reçues.
- **AC-8:** Un run batch de sous-agent dont la sortie est invalide puis corrigée enregistre l'issue finale, le nombre d'erreurs et
  de corrections, l'étape de workflow, l'agent producteur et les versions de toolsets.
- **AC-9:** Un message utilisateur envoyé pendant qu'un script du tour s'exécute apparaît dans la requête d'inférence suivante
  du même tour, après le résultat de l'outil, sans ouvrir de second tour.
- **AC-10:** Une étiquette ajoutée à un run après la fin de la session est restituée à la restauration avec son émetteur et sa
  date ; ajouter une seconde étiquette conserve la première.
- **AC-11:** Avec un fournisseur simulé dont la première réponse n'a ni texte ni appel d'outil mais du raisonnement, puis
  répond « fait », le tour est valide et sa réponse est « fait » ; la requête de la relance se termine par le message correctif,
  l'historique garde le raisonnement de la réponse écartée marqué vide, et un événement de réponse vide a été émis. Si la
  relance est vide elle aussi, le tour échoue avec le message fixe et l'historique reste valide.
- **AC-12:** Avec un fournisseur simulé dont la réponse est coupée par la limite de sortie sans texte ni appel d'outil et porte du
  raisonnement, le tour échoue sans relance ; l'historique garde le raisonnement partiel marqué tronqué, et la requête suivante
  du modèle (nouveau tour) ne le contient pas.

- **AC-13:** Deux portes de tour partagées (une implémentation de test qui partage son état, simulant deux processus) refusent
  un second tour actif sur la même session avec `TurnActive`, accordent un permis à une autre session, et accordent de nouveau la
  session après la destruction du permis ; la porte par défaut garde son comportement (FR-4).
- **AC-14:** Avec une porte de test dont le permis déclenche son signal de perte pendant un tour (inférence ou script en cours),
  le tour se termine `Cancelled`, l'événement `TurnLeaseLost` précède `TurnEnded`, aucun appel d'outil n'est laissé sans
  résultat dans l'historique en mémoire, et le stockage n'a reçu aucune sauvegarde pour ce tour.

- **AC-15:** Un script qui échoue à la ligne 3, colonne 5 produit un événement `Script` dont la classe et la position sont celles de
  l'erreur ; un script réussi n'en porte aucune ; un événement `Script` sérialisé sans ces champs se relit, et les champs absents ne
  sont pas écrits ; ni la position ni la classe ne révèlent un secret.

- **AC-16:** Une session restaurée et relancée avec un prompt système et des définitions d'outils différents : la requête porte les
  nouveaux, un segment `Restore` s'ajoute à l'état et la frontière correspondante à l'historique, les segments antérieurs restent
  intacts et l'historique envoyé couvre tout ce qui suit la dernière compaction. Avec le même contexte, aucun segment ne s'ajoute et
  la requête est inchangée.

- **AC-17:** Sous horloge manuelle, après un tour avec appel d'outil, les messages utilisateur, assistant et résultat d'outil portent
  des instants croissants, identiques après sauvegarde et relecture. Une session du format antérieur se charge avec des messages sans
  instant. La requête envoyée au modèle est identique à celle d'avant le changement.

- **AC-18:** Une session montée par la façade pour chaque nature annonce `rhai_pad` et `skill`, répond à `session_context()` depuis un
  script, expose exactement les modules que la table des modules natifs donne à cette nature et envoie un prompt rendu. Chaque élément
  que le skill intégré cite répond dans cette session.
- **AC-19:** Un montage par la façade sans l'équipement d'un module de la table échoue en nommant le module, et réussit sans lui
  quand l'hôte l'a retiré explicitement ; un toolset en échec d'assemblage n'empêche pas le montage, n'est ni présenté ni cité par
  `skill`, et un événement le nomme avec sa raison.

- **AC-20:** Avec un profil qui active les événements et un fournisseur simulé qui émet deux fragments de raisonnement puis du texte, `ReasoningDelta` suit cet ordre, l'historique conserve le raisonnement complet et `ReplayMode` ne change pas.
- **AC-21:** Sans activation, aucun `ReasoningDelta` n'est émis ; avec un plafond de `N` caractères, le cumul des textes émis ne dépasse pas `N`, les secrets sont masqués avant la borne et l'historique et le rejeu restent intacts.
- **AC-22:** Sous horloge manuelle, un tour avec plusieurs appels et un outil émet `TurnStats` avant `TurnEnded` avec les durées, les TTFT par tentative et leur moyenne, le débit, le nombre d'étapes hors résumeur de compaction et les cumuls attendus ; une réponse sans fragment texte donne un TTFT absent et sans tentative retenue pour le décodage, le débit est absent.
- **AC-23:** Un tour annulé ou en échec après `TurnStarted` émet aussi `TurnStats` avant `TurnEnded`.
- **AC-24:** Avec un fournisseur qui n'implémente que `complete` et une réponse portant du raisonnement, le flux typé transmet d'abord les fragments texte puis un `Reasoning` agrégé en fin de flux, sans dupliquer le raisonnement.

## Réalisation SpecDD

Specs dans `src/session/` (une par fichier source, spec de répertoire `session.sdd` comprise), implémentées (des tâches de durcissement restent listées dans les `Tasks` de certaines specs) :

- `session.sdd` : spec de répertoire (frontière : aucune E/S, aucun processus, aucune horloge système).
- `id.sdd` : identifiants typés de session, de tour et de run.
- `format.sdd` : version du format de session et règle de compatibilité à la restauration (FR-3, AC-2).
- `error.sdd` : erreur typée du module.
- `history.sdd` : historique persisté, raisonnement, appels d'outils, frontières de segment, réponses écartées (FR-1, FR-16).
- `segment.sdd` : contexte d'un segment tel que le modèle l'a reçu (prompt rendu, tools natifs, profil résolu).
- `tagged_value.sdd` : valeurs de variables étiquetées par leur type réel (`char`, `blob`, entier, flottant).
- `state.sdd` : état persisté et (dé)sérialisation JSON, nature de la session, parent, cible d'inspection (FR-1, FR-2).
- `store.sdd` : trait de stockage de l'hôte et stockage mémoire (FR-1, DEC-1).
- `redact.sdd`, `audit.sdd` : masquage des secrets, enregistrements d'audit des scripts et des appels MCP (CON-3).
- `event.sdd` : événements observables et canal vers l'hôte, dont `TextDelta`, `McpReconnect` et `TargetOpened` (FR-6, FR-21, FR-22, BR-5).
- `cancel.sdd`, `backoff.sdd`, `turn_gate.sdd` : annulation, calendrier des réessais, porte de tour remplaçable et son implémentation en mémoire, au plus un tour actif par session (FR-4, FR-5, FR-7, FR-17, NFR-2).
- `label.sdd`, `signals.sdd` : étiquettes de l'hôte et signaux de qualité par tour et par run (FR-13, DEC-12, DEC-13).
- `notice.sdd` : messages système signalant au LLM ce qui a changé à la restauration.

État au 2026-11-01 : tout est livré, y compris la **boucle de tour** (FR-4 à FR-7, FR-14, AC-3, AC-8 à AC-11), réalisée dans `src/runtime/` (`turn.sdd`), avec le masquage des secrets coupés entre deux fragments de streaming (`event.sdd` #5 à #7). Le format est relu puis réécrit en version courante (`state.sdd` #5) ; le diff de provenance utilise `vynil_core::Semver` (`notice.sdd` #3). La **restauration complète** (FR-3, AC-2, `session.sdd` #3) est livrée par `restore_session` dans `src/runtime/` (`runtime/restore.sdd`, lot S1, validé le 2026-11-01) ; le domaine `session` reste sans dépendance sur `scratchpad` (décision du 2026-10-31).

État au 2026-11-04 (lot 0.2.0) : livré, `FR-16` (réponse vide non valide et relancée une fois, raisonnement d'une réponse écartée conservé : `Message::Discarded`, `DiscardCause`, format 1.1, événement `EmptyResponse`).
