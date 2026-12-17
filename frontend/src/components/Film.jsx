import { useState, useRef } from "react";
import { Pause, Play, X } from "lucide-react";
const files = import.meta.glob("../assets/*.webp", {
  eager: true,
  import: "default",
});
const photos = [
  [
    0,
    "New Delhi",
    "NDLS",
    "Sumita Roy Dutta",
    "Low_visibility_due_to_Smog_at_New_Delhi_Railway_station_31st_Dec_2017_after_9AM_DSCN8829_1.jpg",
  ],
  [
    1,
    "Ghaziabad",
    "GZB",
    "Akash Soni",
    "Dudheshwar_Nath_Temple.jpg",
    "Dudheshwar Nath Temple",
  ],
  [
    2,
    "Kanpur",
    "CNB",
    "Udayraj18",
    "JK_Temple%28Juggilal_Kamlapati_temple%29_is_a_temple_in_the_Indian_city_of_Kanpur.It_is_considered_to_be_a_unique_blend_of_ancient_and_modern_architecture.jpg",
    "JK Temple",
  ],
  [3, "Lucknow Charbagh", "LKO", "Ravi Dwivedi", "Charbagh_Railway.jpg"],
  [
    4,
    "Ambala Cantt",
    "UMB",
    "ArmouredCyborg",
    "Ambala_Cantt_station.jpg",
    "Station by night",
  ],
  [
    6,
    "Aligarh",
    "ALJN",
    "AJ12119",
    "Victoria_Gate_of_Aligarh_Muslim_University.jpg",
    "Victoria Gate, AMU",
  ],
].map(([id, name, code, author, title, caption]) => ({
  src: files["../assets/" + id + ".webp"],
  name,
  code,
  author,
  title,
  caption,
}));
export function Credits() {
  const ref = useRef();
  return (
    <>
      <button className="credits" onClick={() => ref.current.showModal()}>
        Photo credits
      </button>
      <dialog ref={ref} aria-label="Photo credits">
        <button
          className="close"
          aria-label="Close credits"
          onClick={() => ref.current.close()}
        >
          <X />
        </button>
        <h2>Cities and stations</h2>
        <p>
          Archive images from Wikimedia Commons. These illustrate the network,
          not current conditions. Photos resized, converted to WebP and
          displayed with cropping and tone adjustments. All photos and
          adaptations licensed under{" "}
          <a
            href="https://creativecommons.org/licenses/by-sa/4.0/"
            target="_blank"
            rel="noreferrer"
          >
            CC BY-SA 4.0
          </a>
          .
        </p>
        {photos.map((p) => (
          <a
            className="photo"
            key={p.code}
            target="_blank"
            rel="noreferrer"
            href={"https://commons.wikimedia.org/wiki/File:" + p.title}
          >
            <img src={p.src} alt="" />
            <span>
              {p.name} · {p.code}
              {p.caption && (
                <>
                  <br />
                  {p.caption}
                </>
              )}
              <br />
              <small>© {p.author} · Original ↗</small>
            </span>
          </a>
        ))}
      </dialog>
    </>
  );
}
export function Film({ result }) {
  const [paused, set] = useState(false);
  return (
    <div className={"scene " + (result ? "low" : "")}>
      <div className="camera" aria-hidden="true">
        <div
          className="wheel"
          style={{
            animationPlayState: paused || result ? "paused" : "running",
          }}
        >
          {Array.from({ length: 18 }, (_, i) => {
            const p = photos[[5, 4, 1, 0, 3, 2][i % 6]];
            return (
              <div
                key={i}
                className="frame"
                style={{
                  transform: "rotateY(" + i * 20 + "deg) translateZ(var(--r))",
                }}
              >
                <div className="front">
                  <img
                    src={p.src}
                    alt=""
                    style={{
                      objectPosition: p.code === "ALJN" ? "50% 43%" : "center",
                    }}
                  />
                  <span>{p.name}</span>
                </div>
                <div className="back">
                  <img src={p.src} alt="" />
                </div>
              </div>
            );
          })}
        </div>
      </div>
      {!result && (
        <button
          className="pause"
          onClick={() => set(!paused)}
          aria-label={paused ? "Play filmstrip" : "Pause filmstrip"}
        >
          {paused ? <Play size={15} /> : <Pause size={15} />}
        </button>
      )}
    </div>
  );
}
