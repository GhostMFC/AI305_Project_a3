'use strict'
// Runs the SDK bundled in this DSH installation; does not boot DSH or edit profiles.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

async function main() {
  assert.equal(process.platform, 'win32', 'Run in Windows Desktop Electron, not inside WSL')
  assert.ok(process.versions.electron, 'Use the bundled Electron with ELECTRON_RUN_AS_NODE=1')
  const install = process.env.DSH_INSTALL_DIR
  assert.ok(install, 'Run from the DSH shell or set DSH_INSTALL_DIR to the installed CLI package')
  assert.equal(JSON.parse(fs.readFileSync(path.join(install, 'package.json'), 'utf8')).version, '0.2.2-rc.5')
  const at = (module, anchor = install) => require(require.resolve(module, { paths: [anchor] }))
  const mcpAnchor = path.dirname(require.resolve('@deepseek-ai/dsh-mcp-client/package.json', { paths: [install] }))
  const { Client } = at('@modelcontextprotocol/client', mcpAnchor)
  const { StdioClientTransport } = at('@modelcontextprotocol/client/stdio', mcpAnchor)
  const { entryListSchema } = at('@deepseek-ai/cordis-plugin-include')
  const patch = at('js-yaml').load(fs.readFileSync(path.join(__dirname, 'cordis.patch.yml'), 'utf8'), { schema: entryListSchema })
  const { config } = patch[0].insert[0].config.plugins.find(row => row.id === 'a3-preview-mcp')
  const args = [...config.args]
  const index = args.indexOf('--output-root')
  assert.ok(index > 0 && args.includes('--preview-only'))
  args[index + 1] += '_sdk_probe'
  const transport = new StdioClientTransport({ command: config.command, cwd: config.cwd, args, stderr: 'inherit' })
  const client = new Client({ name: 'a3-local-sdk-probe', version: '0.1.0' })
  const call = async (name, args = {}) => {
    const reply = await client.callTool({ name, arguments: args }, { timeout: config.toolCallTimeoutMs })
    assert.equal(reply.isError, false, `${name}: ${JSON.stringify(reply.content[0])}`)
    assert.equal(reply.content[0].type, 'text')
    return { metadata: JSON.parse(reply.content[0].text), images: reply.content.slice(1) }
  }
  const expected = ['action_status', 'doctor', 'inspect', 'observe', 'read_trace', 'session_open', 'session_status']
  const expectedCameras = ['front', 'left_wrist', 'right_wrist']
  const pngMagic = '89504e470d0a1a0a'
  const decodePng = block => {
    assert.equal(block.type, 'image')
    assert.equal(block.mimeType, 'image/png')
    const bytes = Buffer.from(block.data, 'base64')
    assert.equal(bytes.toString('base64'), block.data)
    assert.equal(bytes.subarray(0, 8).toString('hex'), pngMagic)
    const width = bytes.readUInt32BE(16), height = bytes.readUInt32BE(20)
    assert.ok(width > 0 && height > 0)
    return { bytes, width, height }
  }
  try {
    await client.connect(transport, { timeout: config.startupTimeoutMs })
    const server = client.getServerVersion()
    const names = (await client.listTools()).tools.map(tool => tool.name).sort()
    assert.deepEqual(names, expected)
    if (process.argv.includes('--list-only')) {
      console.log(JSON.stringify({ scope: 'installed-sdk-to-local-stdio-only', server, names }, null, 2))
      return
    }
    const doctor = await call('doctor')
    const open = await call('session_open', { seed: 13000, max_steps: 4 })
    const run_id = open.metadata.run_id
    assert.ok(run_id)
    const denied = await client.callTool({ name: 'act_submit', arguments: {
      run_id, action_id: 'must_not_execute', expected_step: 0, gripper: 'open',
    } }, { timeout: config.toolCallTimeoutMs })
    assert.equal(denied.isError, true)
    assert.match(denied.content[0].text, /not exposed/)
    const first = await call('observe', { run_id })
    const second = await call('observe', { run_id })
    assert.equal(first.metadata.step, 0)
    assert.deepEqual(first.metadata, second.metadata)
    assert.deepEqual(first.metadata.cameras, expectedCameras)
    assert.equal(first.images.length, expectedCameras.length)
    assert.equal(second.images.length, expectedCameras.length)
    const cameras = expectedCameras.map((camera, index) => {
      const { bytes, width, height } = decodePng(first.images[index])
      const equalOnRepeat = bytes.equals(decodePng(second.images[index]).bytes)
      assert.ok(equalOnRepeat, `Repeated observation changed ${camera}`)
      return { camera, width, height, bytes: bytes.length, equalOnRepeat }
    })
    console.log(JSON.stringify({ scope: 'installed-sdk-to-local-stdio-only', server, names, doctor: doctor.metadata,
      outputRoot: args[index + 1], run_id, step: first.metadata.step, forcedActionRejected: true, cameras }, null, 2))
  } finally {
    await client.close()
  }
}

main().catch(error => { console.error(error); process.exitCode = 1 })
