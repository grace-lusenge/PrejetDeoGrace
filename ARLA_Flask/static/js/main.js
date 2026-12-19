// Le navigateur ne lance aucun entraînement : il interroge le processus Python.
const job = document.querySelector("#job");
if (job) {
  const state = document.querySelector("#job-state");
  const log = document.querySelector("#journal");
  const message = document.querySelector("#job-message");
  const terminal = ["termine", "erreur"];
  async function suivi() {
    try {
      const response = await fetch(job.dataset.url, {cache:"no-store"});
      if (!response.ok) throw Error("Suivi indisponible");
      const data = await response.json();
      state.textContent = data.etat.replaceAll("_"," ");
      state.className = "status " + data.etat;
      message.textContent = data.message || "";
      log.textContent = data.journal || "En attente de la première sortie du moteur…";
      log.scrollTop = log.scrollHeight;
      if (terminal.includes(data.etat)) {
        if (!terminal.includes(job.dataset.etat)) location.reload();
      } else setTimeout(suivi, 2000);
    } catch (e) {
      message.textContent = "Connexion au serveur interrompue. Nouvelle tentative…";
      setTimeout(suivi, 5000);
    }
  }
  suivi();
}
const modele=document.querySelector("#modele");
if (modele) modele.addEventListener("change", ()=>{
  document.querySelector("#seuil").value = modele.selectedOptions[0]?.dataset.seuil || "0.5";
});
