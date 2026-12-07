import React, { useState } from 'react';
import './imagery.css';

function regionalImage(latitude, longitude, date) {
  const halfHeight = 0.30;
  const halfWidth = halfHeight / Math.cos(latitude * Math.PI / 180);
  const bounds = [longitude - halfWidth, latitude - halfHeight, longitude + halfWidth, latitude + halfHeight];
  const query = new URLSearchParams({
    SERVICE: 'WMS', VERSION: '1.1.1', REQUEST: 'GetMap', SRS: 'EPSG:4326',
    BBOX: bounds.join(','), WIDTH: '512', HEIGHT: '512', FORMAT: 'image/png',
    LAYERS: 'MODIS_Terra_CorrectedReflectance_TrueColor', STYLES: '', TIME: date,
  });
  return {
    image_url: 'https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?' + query,
    capture_date: date, source: 'NASA GIBS · Terra MODIS daily mosaic',
  };
}

function Capture({ label, data }) {
  const [failed, setFailed] = useState(false);
  return <figure>
    <figcaption><strong>{label}</strong> · {data.capture_date}</figcaption>
    {failed ? <p role="status">The imagery service could not load this view.</p> :
      <img src={data.image_url} alt={label + ' satellite imagery for ' + data.capture_date}
        onError={() => setFailed(true)} />}
    <small>{data.source}</small>
  </figure>;
}

export default function ImageryComparison({ latitude, longitude, apiBase }) {
  const [before, setBefore] = useState('2025-02-12');
  const [after, setAfter] = useState('2025-04-12');
  const [source, setSource] = useState('regional');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function compare(event) {
    event.preventDefault();
    setResult(null);
    setError('');
    if (before >= after) {
      setError('Choose an after date later than the before date.');
      return;
    }
    if (source === 'regional') {
      setResult({ before: regionalImage(latitude, longitude, before), after: regionalImage(latitude, longitude, after) });
      return;
    }
    setBusy(true);
    try {
      const response = await fetch(apiBase + '/api/imagery/compare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ latitude, longitude, before, after }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.before || !data.after) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Site imagery is unavailable. Try the regional view.');
      }
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return <section id="imagery" className="jd-imagery">
    <h3>Satellite imagery comparison</h3>
    <p>Click the map to select a location · {latitude.toFixed(4)}, {longitude.toFixed(4)}</p>
    <form onSubmit={compare}>
      <fieldset disabled={busy} onChange={() => { setResult(null); setError(''); }}>
        <label>Imagery source<select value={source} onChange={e => setSource(e.target.value)}>
          <option value="regional">Regional · NASA daily imagery</option>
          <option value="site">Site · Sentinel-2 (Earth Engine + Copernicus)</option>
        </select></label>
        <label>Before<input required type="date" value={before} onChange={e => setBefore(e.target.value)} /></label>
        <label>After<input required type="date" value={after} max={new Date().toISOString().slice(0,10)} onChange={e => setAfter(e.target.value)} /></label>
        <button className="layer-toggle active" type="submit">{busy ? 'Fetching…' : 'Compare images'}</button>
      </fieldset>
    </form>
    {error && <p role="alert">{error}</p>}
    {result && <div className="jd-captures">
      {['before', 'after'].map(period => <Capture key={period + result[period].image_url} label={period === 'before' ? 'Before' : 'After'} data={result[period]} />)}
    </div>}
  </section>;
}
