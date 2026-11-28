import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0]=[str(Path('tools/official_ai').resolve()),str(Path('tools/browser_runtime').resolve()),str(Path.cwd())]


class LauncherModesTests(unittest.TestCase):
    def test_restart_stop_and_records_target_the_current_runner(self):
        from tools.official_ai import launcher as app
        buttons={};variables=[];runners=[];roots=[];opened=[]
        class Variable:
            def __init__(self,value):self.value=value;variables.append(self)
            def get(self):return self.value
            def set(self,value):self.value=value
        class Widget:
            def __init__(self,*args,**kwargs):
                self.options=kwargs
                if kwargs.get('command'):buttons[kwargs['text']]=kwargs['command']
            def pack(self,*args,**kwargs):pass
            def config(self,**kwargs):self.options.update(kwargs)
        class Runner:
            def __init__(self,*args):
                self.stop=threading.Event();self.pause=threading.Event();self.messages=queue.Queue();self.output=Path('records')/str(len(runners));self.nickname=args[5];runners.append(self)
            def work(self):pass
        class Thread:
            def __init__(self,*args,**kwargs):pass
            def start(self):pass
            def is_alive(self):return False
        class Root:
            def __init__(self):roots.append(self)
            def title(self,*args):pass
            def geometry(self,*args):pass
            def attributes(self,*args):pass
            def protocol(self,*args):pass
            def after(self,delay,callback):self.refresh=callback
            def mainloop(root):
                variables[1].set('下场昵称');buttons['使用此昵称']();self.assertIsNone(runners[0].nickname)
                variables[0].set(app.LABELS['neural']);buttons['重开所选版本']();root.refresh()
                self.assertEqual(len(runners),2);self.assertFalse(runners[1].stop.is_set())
                buttons['本场记录']();self.assertEqual(opened[-1],str(runners[1].output))
                buttons['停止']();self.assertTrue(runners[1].stop.is_set())
        with patch('tools.official_ai.participation.local_profile',return_value={'nickname':'','profile_id':'test-profile'}),patch.object(app,'Runner',Runner),patch.object(app.threading,'Thread',Thread),patch.object(app.tk,'Tk',Root),patch.object(app.tk,'StringVar',Variable),patch.object(app.os,'startfile',side_effect=opened.append),patch.object(sys,'argv',['launcher','--seconds','1']):
            with patch.object(app.ttk,'Label',Widget),patch.object(app.ttk,'Frame',Widget),patch.object(app.ttk,'Button',Widget),patch.object(app.ttk,'Combobox',Widget),patch.object(app.ttk,'Entry',Widget):app.main()

if __name__=='__main__':unittest.main()
