# Deploy the Markov Interactive Learning Lab

The static lab is served from the docs directory. It does not collect data, require a server-side engine, or depend on a CDN.

## GitHub Pages

1. Open the repository Settings, then Pages.
2. Under Build and deployment, choose GitHub Actions as the source if Pages is not enabled.
3. Run the Deploy Interactive Lab workflow from the main branch (Actions, then Run workflow). Subsequent changes to lab files on main trigger deployment automatically.
4. Confirm the deployment job succeeds and open the URL reported by its github-pages environment.

The expected project-site URL is https://alirezakhatibi.github.io/transition-probability-matrix/ . Do not treat this URL as live until deployment succeeds. Repository administration permissions may be needed for initial Pages activation.

## Verification

The separate Explorer CI workflow runs the numerical JavaScript tests, checks syntax, exercises interactions in Chromium or system Chrome, tests the mobile viewport, and uploads desktop/mobile screenshots as an artifact. This tests browser behavior; manual visual review and live hosting checks are separate tasks.

For offline use, open index.html from the downloaded docs directory with its CSS and JavaScript files intact.
